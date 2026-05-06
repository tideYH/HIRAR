import numpy as np


def calculate_xinfAP(scores: np.ndarray, ground_truth_set: set,
                     depth: int = 1000) -> float:
    if not ground_truth_set:
        return 0.0

    ranked_indices = np.argsort(scores)[::-1][:depth]

    hit_count = 0
    sum_precision = 0.0

    for rank, idx in enumerate(ranked_indices, start=1):
        if idx in ground_truth_set:
            hit_count += 1
            sum_precision += hit_count / rank

    total_relevant = len(ground_truth_set)
    return sum_precision / total_relevant


def calculate_precision_at_k(scores: np.ndarray, ground_truth_set: set,
                             k: int = 10) -> float:
    if not ground_truth_set:
        return 0.0

    ranked_indices = np.argsort(scores)[::-1][:k]
    hits = sum(1 for idx in ranked_indices if idx in ground_truth_set)
    return hits / k


def calculate_recall_at_k(scores: np.ndarray, ground_truth_set: set,
                          k: int = 1000) -> float:
    if not ground_truth_set:
        return 0.0

    ranked_indices = np.argsort(scores)[::-1][:k]
    hits = sum(1 for idx in ranked_indices if idx in ground_truth_set)
    return hits / len(ground_truth_set)


def calculate_ndcg_at_k(scores: np.ndarray, ground_truth_set: set,
                        k: int = 1000) -> float:
    if not ground_truth_set:
        return 0.0

    ranked_indices = np.argsort(scores)[::-1][:k]

    dcg = 0.0
    for rank, idx in enumerate(ranked_indices, start=1):
        if idx in ground_truth_set:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(len(ground_truth_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0:
        return 0.0
    return dcg / idcg
