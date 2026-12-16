"""Layer interface.

Tensor layout is NCHW (batch, channels, height, width) for feature maps and
(batch, features) for flat tensors.  ``input_shape`` / ``output_shape`` never
include the batch axis, e.g. ``(1, 28, 28)`` or ``(128,)``.

Two phases:
  * *shape inference* (``output_shape`` / ``count_params``) is pure arithmetic
    and allocates nothing -- it is what powers the live dimension checker in
    the UI;
  * *build* allocates and initialises the parameters.

Gradient convention: ``backward(dout)`` receives dLoss/dOutput of the layer
**already averaged over the batch** (the loss divides by N exactly once) and
returns dLoss/dInput, storing parameter gradients in ``self.grads()``.
"""
from typing import Dict, List, Tuple

import numpy as np

Shape = Tuple[int, ...]


class Layer:
    kind = "layer"          # short identifier used in configs / UI
    trainable = False

    def __init__(self):
        self.input_shape: Shape = ()
        self.out_shape: Shape = ()
        self.built = False

    # ------------------------------------------------------------ shapes
    def output_shape(self, input_shape: Shape) -> Shape:
        """Shape produced for ``input_shape``; raise ShapeError if incompatible."""
        raise NotImplementedError

    def count_params(self, input_shape: Shape) -> int:
        return 0

    def macs(self, input_shape: Shape) -> int:
        """Multiply-accumulate operations of one forward pass on one sample."""
        return 0

    # ------------------------------------------------------------- build
    def build(self, input_shape: Shape, rng: np.random.Generator, dtype=np.float32) -> None:
        self.input_shape = tuple(input_shape)
        self.out_shape = self.output_shape(self.input_shape)
        self.built = True

    # ----------------------------------------------------------- compute
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # -------------------------------------------------------- parameters
    def params(self) -> List[np.ndarray]:
        return []

    def grads(self) -> List[np.ndarray]:
        return []

    def n_params(self) -> int:
        return int(sum(p.size for p in self.params()))

    def state(self) -> Dict[str, np.ndarray]:
        """Named parameter arrays (for saving / loading)."""
        return {}

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        for name, arr in state.items():
            getattr(self, name)[...] = arr

    # ------------------------------------------------------------- misc
    def config(self) -> Dict:
        return {"type": self.kind}

    @property
    def label(self) -> str:
        return self.kind

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.config()})"
