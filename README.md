# HIRAR: Hierarchical Ranking Re-Aggregation for Ad-hoc Video Search

Official implementation for *"Beyond Positive Feedback: MLLM Hierarchical Ranking Re-aggregation for Ad-hoc Video Search"* (NeurIPS 2026).

## Overview

HIRAR leverages Multimodal Large Language Models (MLLMs) to generate hierarchical relevance feedback and perform optimized ranking re-aggregation for ad-hoc video search. The framework introduces:

- **Basic Semantics Partitioning**: decomposes queries into minimal semantic units via MLLM syntactic analysis.
- **Hierarchical RF Generation**: produces coarse-grained (image-wise) and fine-grained (semantic-wise) feedback through a 3-MLLM majority voting committee.
- **Ranking Re-Aggregation**: updates VLM scores with hard/easy pseudo-query signals and optimizes fusion weights based on inverse variance weighting.

## Requirements

```bash
pip install -r requirements.txt
```

MLLM API keys should be set as environment variables:

```bash
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."
export DASHSCOPE_API_KEY="..."
```

## Data

1. Place TRECVID ground truth files in `data/raw/`.
2. Pre-compute VLM similarity scores and store as `.npy` arrays under `data/features/{MODEL_NAME}/{query_id}.npy`.
3. Organize keyframe images under `data/frames/` for MLLM visual inference.

## Running Experiments

```bash
# Run HIRAR on a specific query set
python src/main.py --config configs/default.yaml --query-set tv22 --mode hirar

# Run all baseline RA methods
python src/main.py --config configs/default.yaml --query-set tv22 --mode baseline_all

# Run across all query sets (tv16-tv23)
bash scripts/run_baselines.sh
```

## Testing

```bash
python tests/test_pipeline.py
```

## Key Hyperparameters

All settings are in `configs/default.yaml`:

| Parameter | Default | Description |
|:---|:---:|:---|
| `feedback.K` | 30 | Number of top-K shots selected for feedback |
| `aggregation.alpha` | 1.0 | Weight for hard semantic score enhancement |
| `aggregation.beta` | 1.0 | Weight for easy semantic score suppression |
| `mllm.majority_vote_threshold` | 2 | Votes required for positive decision (out of 3) |
| `evaluation.depth` | 1000 | Ranking depth for xinfAP evaluation |

## Acknowledgements

This work builds upon the TRECVID Ad-hoc Video Search (AVS) benchmark. We thank the TRECVID organizers for providing evaluation infrastructure and ground truth annotations.
