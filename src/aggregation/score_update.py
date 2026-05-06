import numpy as np


class HierarchicalScoreUpdater:

    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self.alpha = alpha
        self.beta = beta

    def update(self, s_orig: np.ndarray, s_hard: np.ndarray,
               s_easy: np.ndarray) -> np.ndarray:
        return s_orig + self.alpha * s_hard - self.beta * s_easy
