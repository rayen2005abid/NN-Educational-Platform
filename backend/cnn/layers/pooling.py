"""Max, Min and Average pooling.

Every channel is pooled independently over k x k windows moved by `stride`.

  * Max pooling  y = max(window)   -> gradient goes ONLY to the arg-max pixel.
  * Min pooling  y = min(window)   -> gradient goes ONLY to the arg-min pixel.
  * Avg pooling  y = mean(window)  -> gradient is spread evenly (1/k^2 each).

When windows overlap (stride < k) a pixel can receive gradient from several
windows; ``scatter_windows`` accumulates them.
"""
import numpy as np

from ..errors import ConfigError, ShapeError
from ..utils import conv_output_size, extract_windows, scatter_windows
from .base import Layer, Shape


class Pool2D(Layer):
    mode = "max"

    def __init__(self, pool_size: int = 2, stride: int = None):
        super().__init__()
        if pool_size < 1:
            raise ConfigError("pool_size must be >= 1.")
        self.pool_size = int(pool_size)
        self.stride = int(stride) if stride else int(pool_size)
        if self.stride < 1:
            raise ConfigError("stride must be >= 1.")
        self._cache = None

    @property
    def kind(self):  # type: ignore[override]
        return f"{self.mode}pool"

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) != 3:
            raise ShapeError(
                f"Pooling needs an image-like input (channels, height, width) "
                f"but received a flat tensor of shape {tuple(input_shape)}."
            )
        c, h, w = input_shape
        oh = conv_output_size(h, self.pool_size, self.stride, 0, "height")
        ow = conv_output_size(w, self.pool_size, self.stride, 0, "width")
        return (c, oh, ow)

    def forward(self, x, training=True):
        n, c = x.shape[:2]
        k, s = self.pool_size, self.stride
        _, oh, ow = self.out_shape
        win = extract_windows(x, k, k, s, oh, ow).reshape(n, c, k * k, oh, ow)
        if self.mode == "max":
            idx = win.argmax(axis=2)
            out = np.take_along_axis(win, idx[:, :, None], axis=2)[:, :, 0]
        elif self.mode == "min":
            idx = win.argmin(axis=2)
            out = np.take_along_axis(win, idx[:, :, None], axis=2)[:, :, 0]
        else:
            idx = None
            out = win.mean(axis=2)
        self._cache = (idx, x.shape)
        return out

    def backward(self, dout):
        idx, x_shape = self._cache
        n, c, oh, ow = dout.shape
        k, s = self.pool_size, self.stride
        if self.mode == "avg":
            dwin = np.broadcast_to(dout[:, :, None] / (k * k), (n, c, k * k, oh, ow)).copy()
        else:
            dwin = np.zeros((n, c, k * k, oh, ow), dtype=dout.dtype)
            np.put_along_axis(dwin, idx[:, :, None], dout[:, :, None], axis=2)
        dwin = dwin.reshape(n, c, k, k, oh, ow)
        return scatter_windows(dwin, x_shape, s)

    def config(self):
        return {"type": self.kind, "pool_size": self.pool_size, "stride": self.stride}

    @property
    def label(self) -> str:
        return f"{self.mode.capitalize()}Pool {self.pool_size}x{self.pool_size}/{self.stride}"


class MaxPool2D(Pool2D):
    mode = "max"


class MinPool2D(Pool2D):
    mode = "min"


class AvgPool2D(Pool2D):
    mode = "avg"
