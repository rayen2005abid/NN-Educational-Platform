"""Bridges between feature maps (N, C, H, W) and fully connected layers (N, D)."""
import numpy as np

from ..errors import ShapeError
from .base import Layer, Shape


class Flatten(Layer):
    """(N, C, H, W) -> (N, C*H*W).  No parameters; backward just reshapes."""
    kind = "flatten"

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) == 1:
            raise ShapeError("The tensor is already flat: remove the Flatten layer.")
        return (int(np.prod(input_shape)),)

    def forward(self, x, training=True):
        self._in_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._in_shape)

    @property
    def label(self) -> str:
        return "Flatten"


class GlobalAveragePooling2D(Layer):
    """(N, C, H, W) -> (N, C): each feature map is replaced by its mean.

    Far fewer parameters downstream than Flatten, and independent of H and W.
    Backward spreads the gradient evenly over the H*W pixels of each map.
    """
    kind = "gap"

    def output_shape(self, input_shape: Shape) -> Shape:
        if len(input_shape) != 3:
            raise ShapeError(
                "Global Average Pooling needs feature maps (channels, height, width)."
            )
        return (input_shape[0],)

    def forward(self, x, training=True):
        self._in_shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout):
        n, c, h, w = self._in_shape
        return np.broadcast_to(dout[:, :, None, None] / (h * w), self._in_shape).copy()

    @property
    def label(self) -> str:
        return "GlobalAvgPool"
