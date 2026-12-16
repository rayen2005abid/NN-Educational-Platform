"""Numerical gradient checks: backprop must match finite differences.

This is the core evidence that the hand-written backward passes are correct.
We work in float64 and compare analytic vs central-difference gradients of a
scalar loss  L = sum(out * R)  with a fixed random tensor R.
"""
import numpy as np
import pytest

from cnn.layers import (
    AvgPool2D, Conv2D, Dense, Flatten, GlobalAveragePooling2D, LeakyReLU, MaxPool2D,
    MinPool2D, ReLU, Sigmoid, Softmax, Tanh,
)
from cnn.losses import CategoricalCrossEntropy, MeanSquaredError
from cnn.model import Sequential

RNG = np.random.default_rng(123)
TOL = 1e-6


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def rel_err(a, b):
    """max |a-b| relative to the largest gradient magnitude (robust to ~0 entries)."""
    scale = max(np.abs(a).max(), np.abs(b).max(), 1e-8)
    return np.max(np.abs(a - b)) / scale


def check_layer(layer, in_shape, batch=3):
    layer.build(in_shape, np.random.default_rng(0), np.float64)
    x = RNG.standard_normal((batch,) + tuple(in_shape))
    out = layer.forward(x)
    R = RNG.standard_normal(out.shape)
    loss = lambda: float((layer.forward(x) * R).sum())
    dx = layer.backward(R.copy())
    assert rel_err(dx, num_grad(loss, x)) < TOL, f"input grad of {layer}"
    for p, g in zip(layer.params(), layer.grads()):
        assert rel_err(g, num_grad(loss, p)) < TOL, f"param grad of {layer}"


@pytest.mark.parametrize("kernel,stride,padding", [
    (3, 1, 0), (3, 1, 1), (3, 2, 0), (3, 2, 1), (5, 1, "same"), (2, 2, 0), (1, 1, 0),
])
def test_conv(kernel, stride, padding):
    check_layer(Conv2D(3, kernel, stride, padding), (2, 8, 8))


def test_conv_non_square_input():
    check_layer(Conv2D(2, 3, 1, 1), (3, 6, 9))


@pytest.mark.parametrize("cls", [MaxPool2D, MinPool2D, AvgPool2D])
@pytest.mark.parametrize("size,stride", [(2, 2), (3, 3), (3, 1), (2, 1)])
def test_pooling(cls, size, stride):
    check_layer(cls(size, stride), (2, 7, 7))


def test_flatten_gap_dense():
    check_layer(Flatten(), (2, 4, 4))
    check_layer(GlobalAveragePooling2D(), (3, 5, 5))
    check_layer(Dense(5), (7,))


@pytest.mark.parametrize("layer", [ReLU(), LeakyReLU(0.1), Sigmoid(), Tanh()])
def test_activations(layer):
    check_layer(layer, (2, 4, 4))


def test_softmax_backward():
    check_layer(Softmax(), (6,))


def _tiny_model(dtype=np.float64):
    blocks = [
        {"type": "conv", "filters": 3, "kernel_size": 3, "padding": "same", "activation": "tanh"},
        {"type": "maxpool", "pool_size": 2},
        {"type": "conv", "filters": 2, "kernel_size": 3, "activation": "sigmoid"},
        {"type": "avgpool", "pool_size": 2},
        {"type": "flatten"},
        {"type": "dense", "units": 6, "activation": "tanh"},
    ]
    return Sequential.from_blocks(blocks, (1, 12, 12), 4, seed=1, dtype=dtype)


@pytest.mark.parametrize("loss", [CategoricalCrossEntropy(), MeanSquaredError()])
def test_full_network_gradients(loss):
    """Whole CNN (conv, pools, flatten, dense, softmax) against finite differences."""
    model = _tiny_model()
    x = RNG.standard_normal((4, 1, 12, 12))
    y = np.array([0, 1, 2, 3])
    model.loss_and_backward(x, y, loss)
    analytic = [g.copy() for g in model.grads()]
    f = lambda: loss.forward(model.forward(x), y)
    for p, g in zip(model.params(), analytic):
        assert rel_err(g, num_grad(f, p)) < 1e-5


def test_fused_softmax_ce_equals_full_jacobian_path():
    """dz = (p - y)/N must equal backprop through Softmax.backward."""
    model = _tiny_model()
    x = RNG.standard_normal((5, 1, 12, 12))
    y = np.array([0, 1, 2, 3, 0])
    ce = CategoricalCrossEntropy()
    model.loss_and_backward(x, y, ce)
    fused = [g.copy() for g in model.grads()]
    p = model.forward(x)
    model.backward(ce.backward(p, y))
    for a, b in zip(fused, model.grads()):
        assert rel_err(a, b) < 1e-8
