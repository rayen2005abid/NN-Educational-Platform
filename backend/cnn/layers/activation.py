"""Element-wise activations and the Softmax output layer.

Each activation stores what it needs in forward and returns
``dout * f'(z)`` in backward.
"""
import numpy as np

from ..errors import ShapeError
from .base import Layer, Shape


class _Elementwise(Layer):
    def output_shape(self, input_shape: Shape) -> Shape:
        return tuple(input_shape)


class ReLU(_Elementwise):
    """f(z) = max(0, z);  f'(z) = 1 if z > 0 else 0."""
    kind = "relu"

    def forward(self, x, training=True):
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask

    @property
    def label(self):
        return "ReLU"


class LeakyReLU(_Elementwise):
    """f(z) = z if z > 0 else alpha*z  (avoids 'dead' neurons)."""
    kind = "leaky_relu"

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x, training=True):
        self._mask = x > 0
        return np.where(self._mask, x, self.alpha * x)

    def backward(self, dout):
        return dout * np.where(self._mask, 1.0, self.alpha).astype(dout.dtype)

    def config(self):
        return {"type": self.kind, "alpha": self.alpha}

    @property
    def label(self):
        return "LeakyReLU"


class Sigmoid(_Elementwise):
    """f(z) = 1/(1+e^-z);  f'(z) = f(z)(1-f(z)).  Implemented overflow-safe."""
    kind = "sigmoid"

    def forward(self, x, training=True):
        out = np.empty_like(x)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        e = np.exp(x[~pos])
        out[~pos] = e / (1.0 + e)
        self._out = out
        return out

    def backward(self, dout):
        return dout * self._out * (1.0 - self._out)

    @property
    def label(self):
        return "Sigmoid"


class Tanh(_Elementwise):
    """f(z) = tanh(z);  f'(z) = 1 - tanh(z)^2."""
    kind = "tanh"

    def forward(self, x, training=True):
        self._out = np.tanh(x)
        return self._out

    def backward(self, dout):
        return dout * (1.0 - self._out ** 2)

    @property
    def label(self):
        return "Tanh"


class Softmax(Layer):
    """Turns logits (N, K) into class probabilities.

    p_k = exp(z_k - max z) / sum_j exp(z_j - max z)      (max-shift for stability)

    Backward (full Jacobian-vector product):  dz = p * (dp - sum_k(dp_k * p_k)).
    When paired with cross-entropy the model uses the fused shortcut dz = p - y
    (see Sequential.loss_and_backward); both paths are unit-tested to agree.
    """
    kind = "softmax"

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) != 1:
            raise ShapeError("Softmax needs a flat vector of class scores.")
        return tuple(input_shape)

    def forward(self, x, training=True):
        z = x - x.max(axis=1, keepdims=True)
        e = np.exp(z)
        self._p = e / e.sum(axis=1, keepdims=True)
        return self._p

    def backward(self, dout):
        p = self._p
        return p * (dout - (dout * p).sum(axis=1, keepdims=True))

    @property
    def label(self):
        return "Softmax"


ACTIVATION_LAYERS = {
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
}
