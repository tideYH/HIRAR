#!/bin/bash
set -e

echo "=============================================="
echo "  HIRAR Pipeline - Run Experiments"
echo "=============================================="

CONFIG=${1:-"configs/default.yaml"}
QUERY_SET=${2:-"tv22"}
MODE=${3:-"hirar"}

echo "Config: $CONFIG"
echo "Query Set: $QUERY_SET"
echo "Mode: $MODE"
echo "----------------------------------------------"

python src/main.py \
    --config "$CONFIG" \
    --query-set "$QUERY_SET" \
    --mode "$MODE"
