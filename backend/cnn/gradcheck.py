"""Numerical gradient checking (finite differences) for a whole network.

Used by the test-suite *and* exposed in the UI ("Verify my backprop"), so the
user can see that the hand-written backward pass matches the numerical
derivative for **their own architecture**.
"""
from typing import Any, Dict, List

import numpy as np

from .model import Sequential
from .losses import CategoricalCrossEntropy


def check_model(model: Sequential, X: np.ndarray, y: np.ndarray, entries_per_tensor: int = 6,
                eps: float = 1e-5, seed: int = 0) -> List[Dict[str, Any]]:
    """Compare analytic and central-difference gradients on random entries.

    ``model`` should be float64 for a meaningful result.  Returns one row per
    parameter tensor with the worst relative error found.
    """
    rng = np.random.default_rng(seed)
    loss = CategoricalCrossEntropy()
    # Biases start at 0 and image backgrounds are exactly 0, so many ReLU inputs would sit
    # precisely on the kink (where the derivative is undefined and finite differences
    # disagree by construction).  Small random biases move them off the corner.
    for p in model.params():
        if p.ndim == 1:
            p[...] = rng.normal(0.0, 0.1, p.shape)
    model.loss_and_backward(X, y, loss)
    analytic = [g.copy() for g in model.grads()]
    rows = []
    li = 0
    names: List[str] = []
    for layer in model.layers:
        for pname in layer.state():
            names.append(f"{layer.label} · {pname}")
    for name, p, g in zip(names, model.params(), analytic):
        worst = 0.0
        flat = p.reshape(-1)
        picks = rng.choice(flat.size, size=min(entries_per_tensor, flat.size), replace=False)
        for k in picks:
            old = flat[k]
            flat[k] = old + eps
            fp = loss.forward(model.forward(X), y)
            flat[k] = old - eps
            fm = loss.forward(model.forward(X), y)
            flat[k] = old
            num = (fp - fm) / (2 * eps)
            ana = g.reshape(-1)[k]
            denom = max(abs(num), abs(ana), 1e-7)
            worst = max(worst, abs(num - ana) / denom if denom > 1e-7 else abs(num - ana))
        rows.append({"tensor": name, "shape": list(p.shape), "max_rel_error": float(worst),
                     "ok": bool(worst < 1e-4)})
    return rows
