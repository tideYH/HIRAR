import numpy as np


class RankingAggregator:

    def aggregate(self, s_hat: np.ndarray, w_hat: np.ndarray) -> np.ndarray:
        return np.dot(w_hat, s_hat)
