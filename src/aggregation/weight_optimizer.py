import numpy as np


class FusionWeightOptimizer:

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def optimize(self, s_orig: np.ndarray, a_m: np.ndarray,
                 G_set: list) -> np.ndarray:
        N = s_orig.shape[0]

        v_nm = s_orig[:, G_set] * a_m[G_set]

        inv_variances = np.zeros(N)
        for n in range(N):
            variance = np.var(v_nm[n, :])
            if variance < self.epsilon:
                variance = self.epsilon
            inv_variances[n] = 1.0 / variance

        w_hat = inv_variances / np.sum(inv_variances)
        return w_hat
