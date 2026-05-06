import numpy as np
from abc import ABC, abstractmethod


class BaseAggregator(ABC):

    @abstractmethod
    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        pass


class MeanRA(BaseAggregator):

    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        N = s_orig.shape[0]
        w = np.ones(N) / N
        return np.dot(w, s_orig)


class HPA(BaseAggregator):

    def __init__(self, max_iter: int = 100, tol: float = 1e-6):
        self.max_iter = max_iter
        self.tol = tol

    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        rankings = np.zeros_like(s_orig)
        for n in range(N):
            order = np.argsort(s_orig[n])[::-1]
            for rank, idx in enumerate(order):
                rankings[n, idx] = rank + 1

        borda_scores = M - rankings + 1

        w = np.ones(N) / N
        for _ in range(self.max_iter):
            agg_scores = np.dot(w, borda_scores)
            consensus_rank = np.argsort(np.argsort(-agg_scores)) + 1

            new_w = np.zeros(N)
            for n in range(N):
                correlation = np.corrcoef(rankings[n], consensus_rank)[0, 1]
                new_w[n] = max(0, -correlation)

            if np.sum(new_w) > 0:
                new_w = new_w / np.sum(new_w)
            else:
                new_w = np.ones(N) / N

            if np.max(np.abs(new_w - w)) < self.tol:
                break
            w = new_w

        return np.dot(w, s_orig)


class ExponentialRA(BaseAggregator):

    def __init__(self, k: float = 0.01):
        self.k = k

    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        rankings = np.zeros_like(s_orig)
        for n in range(N):
            order = np.argsort(s_orig[n])[::-1]
            for rank, idx in enumerate(order):
                rankings[n, idx] = rank + 1

        exp_scores = np.exp(-self.k * rankings)
        return np.sum(exp_scores, axis=0)


class DIBRA(BaseAggregator):

    def __init__(self, max_iter: int = 50, tol: float = 1e-6):
        self.max_iter = max_iter
        self.tol = tol

    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        rankings = np.zeros((N, M), dtype=int)
        for n in range(N):
            order = np.argsort(s_orig[n])[::-1]
            for rank, idx in enumerate(order):
                rankings[n, idx] = rank + 1

        w = np.ones(N) / N

        for _ in range(self.max_iter):
            agg_scores = np.dot(w, s_orig)
            consensus_rank = np.argsort(np.argsort(-agg_scores)) + 1

            new_w = np.zeros(N)
            for n in range(N):
                dist = np.sqrt(np.mean((rankings[n] - consensus_rank) ** 2))
                new_w[n] = 1.0 / (dist + 1e-8)

            new_w = new_w / np.sum(new_w)

            if np.max(np.abs(new_w - w)) < self.tol:
                break
            w = new_w

        return np.dot(w, s_orig)


class GRA(BaseAggregator):

    def __init__(self, damping: float = 0.85, max_iter: int = 100,
                 tol: float = 1e-6):
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

    def aggregate(self, s_orig: np.ndarray, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        similarity_matrix = np.corrcoef(s_orig)
        similarity_matrix = np.maximum(similarity_matrix, 0)
        np.fill_diagonal(similarity_matrix, 0)

        row_sums = similarity_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        transition_matrix = similarity_matrix / row_sums

        pagerank = np.ones(N) / N
        for _ in range(self.max_iter):
            new_pagerank = (
                (1 - self.damping) / N +
                self.damping * transition_matrix.T @ pagerank
            )
            if np.max(np.abs(new_pagerank - pagerank)) < self.tol:
                break
            pagerank = new_pagerank

        w = pagerank / np.sum(pagerank)
        return np.dot(w, s_orig)


class IRA(BaseAggregator):

    def aggregate(self, s_orig: np.ndarray, y_hat: np.ndarray = None,
                  G_set: list = None, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        if y_hat is None or G_set is None:
            return MeanRA().aggregate(s_orig)

        G_positive = [idx for idx in G_set if y_hat[idx] == 1]

        if not G_positive:
            return MeanRA().aggregate(s_orig)

        w = np.zeros(N)
        for n in range(N):
            scores_pos = s_orig[n, G_positive]
            std_n = np.std(scores_pos)
            if std_n < 1e-8:
                std_n = 1e-8
            w[n] = 1.0 / std_n

        w = w / np.sum(w)
        return np.dot(w, s_orig)


class QIIRA(BaseAggregator):

    def __init__(self, num_qubits: int = 4):
        self.num_qubits = num_qubits

    def aggregate(self, s_orig: np.ndarray, y_hat: np.ndarray = None,
                  G_set: list = None, **kwargs) -> np.ndarray:
        N, M = s_orig.shape

        if y_hat is None or G_set is None:
            return MeanRA().aggregate(s_orig)

        G_positive = [idx for idx in G_set if y_hat[idx] == 1]

        if not G_positive:
            return MeanRA().aggregate(s_orig)

        w_classical = np.zeros(N)
        for n in range(N):
            scores_pos = s_orig[n, G_positive]
            std_n = np.std(scores_pos)
            if std_n < 1e-8:
                std_n = 1e-8
            w_classical[n] = 1.0 / std_n

        theta = np.pi * w_classical / (2 * np.max(w_classical))
        w_quantum = np.sin(theta) ** 2

        w_quantum = w_quantum / np.sum(w_quantum)
        return np.dot(w_quantum, s_orig)
