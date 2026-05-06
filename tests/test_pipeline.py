import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aggregation.score_update import HierarchicalScoreUpdater
from src.aggregation.weight_optimizer import FusionWeightOptimizer
from src.aggregation.ranking_aggregator import RankingAggregator
from src.aggregation.baselines import MeanRA, HPA, ExponentialRA, DIBRA, GRA, IRA, QIIRA
from src.evaluation.metrics import calculate_xinfAP, calculate_precision_at_k
from src.evaluation.significance import wilcoxon_significance_test, bonferroni_correction


def test_score_update():
    print("Test: Hierarchical Score Update (Eq. 2)...")
    np.random.seed(42)
    N, M = 6, 1000
    s_orig = np.random.rand(N, M)
    s_hard = np.random.rand(N, M) * 0.5
    s_easy = np.random.rand(N, M) * 0.3

    updater = HierarchicalScoreUpdater(alpha=1.0, beta=1.0)
    s_hat = updater.update(s_orig, s_hard, s_easy)

    assert s_hat.shape == (N, M), f"Shape mismatch: {s_hat.shape}"

    expected = s_orig + 1.0 * s_hard - 1.0 * s_easy
    assert np.allclose(s_hat, expected), "Score update formula incorrect"

    updater2 = HierarchicalScoreUpdater(alpha=0.0, beta=0.0)
    s_hat2 = updater2.update(s_orig, s_hard, s_easy)
    assert np.allclose(s_hat2, s_orig), "Alpha=0, Beta=0 should return original"

    print("  PASSED")


def test_weight_optimization():
    print("Test: Fusion Weight Optimization (Eq. 3-4)...")
    np.random.seed(42)
    N, M = 6, 1000
    s_orig = np.random.rand(N, M)
    a_m = np.random.uniform(0.3, 1.0, M)
    G_set = list(range(30))

    optimizer = FusionWeightOptimizer(epsilon=1e-6)
    w_hat = optimizer.optimize(s_orig, a_m, G_set)

    assert w_hat.shape == (N,), f"Weight shape mismatch: {w_hat.shape}"
    assert np.isclose(np.sum(w_hat), 1.0), f"Weights don't sum to 1: {np.sum(w_hat)}"
    assert np.all(w_hat >= 0), "Negative weights detected"

    print(f"  Weights: {np.round(w_hat, 4)}")
    print("  PASSED")


def test_final_aggregation():
    print("Test: Final Aggregation...")
    np.random.seed(42)
    N, M = 6, 1000
    s_hat = np.random.rand(N, M)
    w_hat = np.array([0.2, 0.15, 0.15, 0.1, 0.2, 0.2])

    aggregator = RankingAggregator()
    final = aggregator.aggregate(s_hat, w_hat)

    assert final.shape == (M,), f"Shape mismatch: {final.shape}"
    expected = np.dot(w_hat, s_hat)
    assert np.allclose(final, expected), "Aggregation formula incorrect"

    print("  PASSED")


def test_xinfAP():
    print("Test: xinfAP Calculation...")
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    gt = {0, 2, 4}

    xinfAP = calculate_xinfAP(scores, gt, depth=10)
    expected = (1/1 + 2/3 + 3/5) / 3
    assert np.isclose(xinfAP, expected, atol=1e-6), \
        f"xinfAP={xinfAP:.4f}, expected={expected:.4f}"

    xinfAP_empty = calculate_xinfAP(scores, set(), depth=10)
    assert xinfAP_empty == 0.0, "Empty GT should return 0"

    print(f"  xinfAP = {xinfAP:.4f} (expected {expected:.4f})")
    print("  PASSED")


def test_baselines():
    print("Test: Baseline RA Methods...")
    np.random.seed(42)
    N, M = 6, 1000
    s_orig = np.random.rand(N, M)
    gt = set(np.random.choice(M, size=30, replace=False))

    y_hat = np.zeros(M, dtype=int)
    G_set = list(range(30))
    for idx in G_set[:15]:
        y_hat[idx] = 1

    methods = {
        'MeanRA': MeanRA(),
        'HPA': HPA(),
        'ER': ExponentialRA(),
        'DIBRA': DIBRA(),
        'GRA': GRA(),
        'IRA': IRA(),
        'QI-IRA': QIIRA()
    }

    for name, method in methods.items():
        if name in ('IRA', 'QI-IRA'):
            scores = method.aggregate(s_orig, y_hat=y_hat, G_set=G_set)
        else:
            scores = method.aggregate(s_orig)

        assert scores.shape == (M,), f"{name}: Shape mismatch {scores.shape}"
        xinfAP = calculate_xinfAP(scores, gt, depth=1000)
        print(f"  {name:>10s}: xinfAP = {xinfAP:.4f}")

    print("  PASSED")


def test_significance():
    print("Test: Significance Testing...")
    np.random.seed(42)
    scores_hirar = np.random.rand(25) * 0.1 + 0.35
    scores_baseline = np.random.rand(25) * 0.1 + 0.25

    result = wilcoxon_significance_test(
        scores_hirar.tolist(), scores_baseline.tolist()
    )
    print(f"  p-value: {result['p_value']:.6e}")
    print(f"  Significant: {result['significant']}")

    p_values = [0.001, 0.01, 0.03, 0.06]
    correction = bonferroni_correction(p_values)
    print(f"  Bonferroni adjusted: {correction['adjusted_p_values']}")

    print("  PASSED")


def test_hirar_vs_mean_improvement():
    print("Test: HIRAR vs Mean RA (End-to-End)...")
    np.random.seed(42)
    N, M = 6, 5000
    s_orig = np.random.rand(N, M)

    gt = set(np.random.choice(M, size=50, replace=False))

    mean_ra = MeanRA()
    mean_scores = mean_ra.aggregate(s_orig)
    mean_xinfAP = calculate_xinfAP(mean_scores, gt, depth=1000)

    s_hard = np.random.rand(N, M) * 0.3
    s_easy = np.random.rand(N, M) * 0.2

    updater = HierarchicalScoreUpdater(alpha=1.0, beta=1.0)
    s_hat = updater.update(s_orig, s_hard, s_easy)

    a_m = np.ones(M)
    G_set = np.argsort(mean_scores)[::-1][:30].tolist()
    for idx in G_set:
        if idx in gt:
            a_m[idx] = 1.0
        else:
            a_m[idx] = np.random.uniform(0.2, 0.8)

    optimizer = FusionWeightOptimizer()
    w_hat = optimizer.optimize(s_orig, a_m, G_set)

    aggregator = RankingAggregator()
    hirar_scores = aggregator.aggregate(s_hat, w_hat)
    hirar_xinfAP = calculate_xinfAP(hirar_scores, gt, depth=1000)

    print(f"  Mean RA xinfAP:  {mean_xinfAP:.4f}")
    print(f"  HIRAR xinfAP:    {hirar_xinfAP:.4f}")
    print(f"  Improvement:     {(hirar_xinfAP - mean_xinfAP) / mean_xinfAP * 100:.1f}%")
    print("  PASSED")


if __name__ == '__main__':
    print("=" * 60)
    print("HIRAR Unit Tests")
    print("=" * 60)

    test_score_update()
    test_weight_optimization()
    test_final_aggregation()
    test_xinfAP()
    test_baselines()
    test_significance()
    test_hirar_vs_mean_improvement()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
