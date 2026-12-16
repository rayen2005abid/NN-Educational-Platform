"""Loss functions.

Both take class *probabilities* ``p`` (N, K) and integer labels ``y`` (N,).
``backward`` returns dLoss/dp **already divided by N**, so layers never
divide by the batch size themselves.
"""
import numpy as np

EPS = 1e-12


def one_hot(y: np.ndarray, n_classes: int, dtype=np.float32) -> np.ndarray:
    out = np.zeros((y.shape[0], n_classes), dtype=dtype)
    out[np.arange(y.shape[0]), y.astype(int)] = 1.0
    return out


class CategoricalCrossEntropy:
    """L = -(1/N) sum_n log p[n, y_n]."""
    name = "cross_entropy"

    def forward(self, p, y):
        n = p.shape[0]
        return float(-np.mean(np.log(p[np.arange(n), y.astype(int)] + EPS)))

    def backward(self, p, y):
        n = p.shape[0]
        d = np.zeros_like(p)
        idx = np.arange(n)
        d[idx, y.astype(int)] = -1.0 / (p[idx, y.astype(int)] + EPS) / n
        return d

    def fused_logit_grad(self, p, y):
        """dL/dz for softmax+CE collapses to (p - onehot)/N (numerically stable)."""
        n = p.shape[0]
        g = p.copy()
        g[np.arange(n), y.astype(int)] -= 1.0
        return g / n


class MeanSquaredError:
    """L = (1/N) sum_n (1/K) sum_k (p_nk - y_nk)^2  against one-hot targets."""
    name = "mse"

    def forward(self, p, y):
        return float(np.mean((p - one_hot(y, p.shape[1], p.dtype)) ** 2))

    def backward(self, p, y):
        n, k = p.shape
        return 2.0 * (p - one_hot(y, k, p.dtype)) / (n * k)


LOSSES = {"cross_entropy": CategoricalCrossEntropy, "mse": MeanSquaredError}


def get_loss(name: str):
    if name not in LOSSES:
        raise ValueError(f"Unknown loss '{name}'. Choose from {list(LOSSES)}.")
    return LOSSES[name]()
