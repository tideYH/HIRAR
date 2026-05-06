#!/bin/bash
set -e

echo "=============================================="
echo "  HIRAR - Run All Baselines"
echo "=============================================="

QUERY_SETS=("tv16" "tv17" "tv18" "tv19" "tv20" "tv21" "tv22" "tv23")

for qs in "${QUERY_SETS[@]}"; do
    echo ""
    echo "--- Query Set: $qs ---"
    python src/main.py \
        --config configs/default.yaml \
        --query-set "$qs" \
        --mode baseline_all
done
