#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "=== EXP 5: Attention-Enriched Transport Vectors ==="
echo "Start: $(date)"
mkdir -p analysis/results/exp5_attention_enrichment
python -u analysis/representation/exp5_attention_enrichment.py 2>&1 | tee analysis/results/exp5_attention_enrichment.log
echo "End: $(date)"
echo "Results: analysis/results/exp5_attention_enrichment/"
