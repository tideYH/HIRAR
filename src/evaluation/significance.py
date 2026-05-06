import numpy as np
from scipy import stats
from itertools import combinations


def wilcoxon_significance_test(scores_a: list, scores_b: list,
                               alternative: str = 'greater') -> dict:
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)

    if len(scores_a) != len(scores_b):
        raise ValueError("Score lists must have equal length.")

    differences = scores_a - scores_b

    non_zero_mask = differences != 0
    if np.sum(non_zero_mask) < 5:
        return {
            'statistic': np.nan,
            'p_value': 1.0,
            'significant': False,
            'note': 'Too few non-zero differences for valid test'
        }

    stat, p_value = stats.wilcoxon(
        scores_a, scores_b, alternative=alternative
    )

    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant': p_value < 0.05
    }


def bonferroni_correction(p_values: list, alpha: float = 0.05) -> dict:
    n_tests = len(p_values)
    adjusted_alpha = alpha / n_tests
    adjusted_p_values = [min(p * n_tests, 1.0) for p in p_values]

    return {
        'original_p_values': p_values,
        'adjusted_p_values': adjusted_p_values,
        'adjusted_alpha': adjusted_alpha,
        'n_tests': n_tests,
        'significant': [p < adjusted_alpha for p in p_values]
    }


def run_pairwise_significance(method_scores: dict,
                              target_method: str = 'HIRAR') -> dict:
    results = {}
    target_scores = method_scores[target_method]

    for method_name, scores in method_scores.items():
        if method_name == target_method:
            continue
        test_result = wilcoxon_significance_test(target_scores, scores)
        results[method_name] = test_result

    all_p_values = [r['p_value'] for r in results.values()]
    correction = bonferroni_correction(all_p_values)

    for i, method_name in enumerate(results.keys()):
        results[method_name]['adjusted_p_value'] = correction['adjusted_p_values'][i]
        results[method_name]['significant_corrected'] = correction['significant'][i]

    return results
