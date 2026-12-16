"""Weight and bias initialisation.

All initialisers take an explicit ``numpy.random.Generator`` so that two runs
with the same seed start from *exactly* the same weights (needed for the
"change one factor at a time" experiments).
"""
from typing import Tuple

import numpy as np


def _fans(shape: Tuple[int, ...]) -> Tuple[int, int]:
    """(fan_in, fan_out) for a dense (in, out) or conv (F, C, kh, kw) weight."""
    if len(shape) == 2:
        return shape[0], shape[1]
    receptive = int(np.prod(shape[2:]))
    return shape[1] * receptive, shape[0] * receptive


def he_normal(shape, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """N(0, 2/fan_in) -- the right scale for ReLU-family activations."""
    fan_in, _ = _fans(shape)
    return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(dtype)


def xavier_uniform(shape, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """U(-a, a) with a = sqrt(6/(fan_in+fan_out)) -- suited to tanh/sigmoid/softmax."""
    fan_in, fan_out = _fans(shape)
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, shape).astype(dtype)


def small_normal(shape, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """N(0, 0.01^2): a naive baseline, kept for the initialisation experiment."""
    return (rng.standard_normal(shape) * 0.01).astype(dtype)


def zeros(shape, rng=None, dtype=np.float32) -> np.ndarray:
    return np.zeros(shape, dtype=dtype)


INITIALIZERS = {
    "he": he_normal,
    "xavier": xavier_uniform,
    "small": small_normal,
    "zeros": zeros,
}


def get_initializer(name: str):
    if name not in INITIALIZERS:
        raise ValueError(f"Unknown initializer '{name}'. Choose from {list(INITIALIZERS)}.")
    return INITIALIZERS[name]
