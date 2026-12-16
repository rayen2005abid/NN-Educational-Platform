"""Fully connected layer:  y = x W + b   with W of shape (in, out)."""
from typing import Dict, List

import numpy as np

from ..errors import ConfigError, ShapeError
from ..init import get_initializer
from .base import Layer, Shape


class Dense(Layer):
    kind = "dense"
    trainable = True

    def __init__(self, units: int, init: str = "he"):
        super().__init__()
        if units < 1:
            raise ConfigError("A dense layer needs at least 1 neuron.")
        self.units = int(units)
        self.init = init
        self.W = self.b = self.dW = self.db = None
        self._x = None

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) != 1:
            raise ShapeError(
                f"A fully connected layer needs a flat input but received feature maps of "
                f"shape {tuple(input_shape)}. Insert Flatten or Global Average Pooling first."
            )
        return (self.units,)

    def count_params(self, input_shape: Shape) -> int:
        return input_shape[0] * self.units + self.units

    def macs(self, input_shape: Shape) -> int:
        return input_shape[0] * self.units

    def build(self, input_shape, rng, dtype=np.float32):
        super().build(input_shape, rng, dtype)
        self.W = get_initializer(self.init)((input_shape[0], self.units), rng, dtype)
        self.b = np.zeros(self.units, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, training=True):
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW[...] = self._x.T @ dout
        self.db[...] = dout.sum(axis=0)
        return dout @ self.W.T

    def params(self) -> List[np.ndarray]:
        return [self.W, self.b]

    def grads(self) -> List[np.ndarray]:
        return [self.dW, self.db]

    def state(self) -> Dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def config(self):
        return {"type": self.kind, "units": self.units, "init": self.init}

    @property
    def label(self) -> str:
        return f"Dense {self.units}"
