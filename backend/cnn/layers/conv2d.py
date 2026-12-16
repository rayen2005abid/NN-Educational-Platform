"""2-D convolution layer (cross-correlation, as in every deep-learning framework).

Forward, for one output pixel of filter f:

    y[n, f, i, j] = b[f] + sum_{c, u, v} W[f, c, u, v] * x[n, c, i*s + u - p, j*s + v - p]

We implement it as ONE matrix product: every sliding window is flattened into
a column of a (C*kh*kw, N*oh*ow) matrix (im2col) and multiplied by the
(F, C*kh*kw) filter matrix.

Backward (with D = dLoss/dY reshaped to (F, N*oh*ow)):

    dW = D @ cols^T          (each filter sums window * upstream-gradient)
    db = sum of D over positions
    dcols = W^T @ D          then scattered back onto the input (col2im)
"""
from typing import Dict, List, Union

import numpy as np

from ..errors import ConfigError, ShapeError
from ..init import get_initializer
from ..utils import (
    conv_output_size, extract_windows, pad_images, scatter_windows, unpad_images,
)
from .base import Layer, Shape


class Conv2D(Layer):
    kind = "conv"
    trainable = True

    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Union[int, str] = 0,
        init: str = "he",
    ):
        super().__init__()
        if filters < 1 or kernel_size < 1 or stride < 1:
            raise ConfigError("filters, kernel_size and stride must be >= 1.")
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding_spec = padding
        self.init = init
        self.W = None
        self.b = None
        self.dW = None
        self.db = None
        self._cache = None

    # padding may be an int, "valid" (=0) or "same" (keeps size when stride == 1)
    @property
    def padding(self) -> int:
        if self.padding_spec == "same":
            return (self.kernel_size - 1) // 2
        if self.padding_spec == "valid":
            return 0
        return int(self.padding_spec)

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) != 3:
            raise ShapeError(
                f"A convolution needs an image-like input (channels, height, width) "
                f"but received a flat tensor of shape {tuple(input_shape)}. "
                f"Move the convolution before Flatten / Dense layers."
            )
        _, h, w = input_shape
        oh = conv_output_size(h, self.kernel_size, self.stride, self.padding, "height")
        ow = conv_output_size(w, self.kernel_size, self.stride, self.padding, "width")
        return (self.filters, oh, ow)

    def count_params(self, input_shape: Shape) -> int:
        c = input_shape[0]
        return self.filters * c * self.kernel_size ** 2 + self.filters

    def macs(self, input_shape: Shape) -> int:
        f, oh, ow = self.output_shape(input_shape)
        return f * oh * ow * input_shape[0] * self.kernel_size ** 2

    def build(self, input_shape, rng, dtype=np.float32):
        super().build(input_shape, rng, dtype)
        c = input_shape[0]
        k = self.kernel_size
        self.W = get_initializer(self.init)((self.filters, c, k, k), rng, dtype)
        self.b = np.zeros(self.filters, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, training=True):
        n = x.shape[0]
        k, s, p = self.kernel_size, self.stride, self.padding
        f, oh, ow = self.out_shape
        xp = pad_images(x, p)
        cols = extract_windows(xp, k, k, s, oh, ow)                    # (N,C,k,k,oh,ow)
        cols = cols.transpose(1, 2, 3, 0, 4, 5).reshape(-1, n * oh * ow)  # (C*k*k, N*oh*ow)
        out = self.W.reshape(f, -1) @ cols + self.b[:, None]            # (F, N*oh*ow)
        out = out.reshape(f, n, oh, ow).transpose(1, 0, 2, 3)
        self._cache = (cols, xp.shape, n)
        return np.ascontiguousarray(out)

    def backward(self, dout):
        cols, padded_shape, n = self._cache
        k, s, p = self.kernel_size, self.stride, self.padding
        f, oh, ow = self.out_shape
        d = dout.transpose(1, 0, 2, 3).reshape(f, -1)                   # (F, N*oh*ow)
        self.dW[...] = (d @ cols.T).reshape(self.W.shape)
        self.db[...] = d.sum(axis=1)
        dcols = (self.W.reshape(f, -1).T @ d)                           # (C*k*k, N*oh*ow)
        c = padded_shape[1]
        dcols = dcols.reshape(c, k, k, n, oh, ow).transpose(3, 0, 1, 2, 4, 5)
        dxp = scatter_windows(dcols, padded_shape, s)
        return unpad_images(dxp, p)

    def params(self) -> List[np.ndarray]:
        return [self.W, self.b]

    def grads(self) -> List[np.ndarray]:
        return [self.dW, self.db]

    def state(self) -> Dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b}

    def config(self):
        return {
            "type": self.kind, "filters": self.filters, "kernel_size": self.kernel_size,
            "stride": self.stride, "padding": self.padding_spec, "init": self.init,
        }

    @property
    def label(self) -> str:
        return f"Conv {self.kernel_size}x{self.kernel_size} x{self.filters}"
