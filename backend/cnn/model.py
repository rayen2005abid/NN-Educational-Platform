"""Sequential CNN: architecture description -> validated, trainable network.

A user architecture is a list of *block specs* (plain dicts, JSON friendly):

    {"type": "conv", "filters": 8, "kernel_size": 3, "stride": 1,
     "padding": "same", "activation": "relu"}
    {"type": "maxpool" | "minpool" | "avgpool", "pool_size": 2, "stride": 2}
    {"type": "flatten"}   {"type": "gap"}
    {"type": "dense", "units": 32, "activation": "relu"}

The output head -- ``Dense(num_classes)`` + ``Softmax`` -- is appended
automatically, so the number of output neurons always matches the dataset.
The input shape (C, H, W) is never hard-coded; it comes from the dataset.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .errors import ConfigError, ShapeError
from .layers import (
    ACTIVATION_LAYERS, AvgPool2D, Conv2D, Dense, Flatten, GlobalAveragePooling2D,
    Layer, MaxPool2D, MinPool2D, Softmax,
)
from .losses import CategoricalCrossEntropy, get_loss

Shape = Tuple[int, ...]

BLOCK_TYPES = ["conv", "maxpool", "minpool", "avgpool", "flatten", "gap", "dense"]
ACTIVATIONS = list(ACTIVATION_LAYERS)


# ----------------------------------------------------------------- building
def _activation(name: Optional[str]) -> Optional[Layer]:
    if not name or name == "none" or name == "linear":
        return None
    if name not in ACTIVATION_LAYERS:
        raise ConfigError(f"Unknown activation '{name}'. Choose from {ACTIVATIONS}.")
    return ACTIVATION_LAYERS[name]()


def expand_blocks(blocks: List[Dict[str, Any]], num_classes: int, init: str = "he") -> List[Layer]:
    """Turn block specs into the flat list of layers (activations become layers)."""
    layers: List[Layer] = []

    def add(layer: Layer, idx: int):
        layer.spec_index = idx  # type: ignore[attr-defined]
        layers.append(layer)

    for idx, b in enumerate(blocks):
        t = b.get("type")
        try:
            if t == "conv":
                add(Conv2D(int(b.get("filters", 8)), int(b.get("kernel_size", 3)),
                           int(b.get("stride", 1)), b.get("padding", 0), init), idx)
                act = _activation(b.get("activation", "relu"))
                if act:
                    add(act, idx)
            elif t in ("maxpool", "minpool", "avgpool"):
                cls = {"maxpool": MaxPool2D, "minpool": MinPool2D, "avgpool": AvgPool2D}[t]
                size = int(b.get("pool_size", 2))
                add(cls(size, int(b.get("stride") or size)), idx)
            elif t == "flatten":
                add(Flatten(), idx)
            elif t == "gap":
                add(GlobalAveragePooling2D(), idx)
            elif t == "dense":
                add(Dense(int(b.get("units", 32)), init), idx)
                act = _activation(b.get("activation", "relu"))
                if act:
                    add(act, idx)
            else:
                raise ConfigError(f"Unknown block type '{t}'. Choose from {BLOCK_TYPES}.")
        except (TypeError, ValueError) as e:
            if isinstance(e, ConfigError):
                raise
            raise ConfigError(f"Block {idx + 1} ({t}): invalid parameter ({e}).")
    # fixed output head, sized from the dataset
    add(Dense(num_classes, "xavier"), len(blocks))
    add(Softmax(), len(blocks))
    return layers


def analyze_architecture(
    blocks: List[Dict[str, Any]], input_shape: Shape, num_classes: int,
) -> Dict[str, Any]:
    """Dimension check of the whole stack, without allocating any weight.

    Returns ``{ok, error, error_block, layers: [...], total_params, total_macs}``;
    each row has input/output shape, parameter count, MACs and receptive field.
    On the first incompatibility the walk stops and ``error`` explains it.
    """
    report: Dict[str, Any] = {
        "ok": True, "error": None, "error_block": None, "layers": [],
        "total_params": 0, "total_macs": 0, "input_shape": list(input_shape),
        "num_classes": num_classes, "warnings": [],
    }
    try:
        layers = expand_blocks(blocks, num_classes)
    except ConfigError as e:
        report.update(ok=False, error=str(e))
        return report

    shape: Shape = tuple(input_shape)
    rf, jump = 1, 1
    for layer in layers:
        row = {
            "layer": layer.label, "type": layer.kind, "block": layer.spec_index,  # type: ignore[attr-defined]
            "input_shape": list(shape), "output_shape": None, "params": 0, "macs": 0,
            "receptive_field": rf,
        }
        try:
            out = layer.output_shape(shape)
        except ShapeError as e:
            report.update(ok=False, error=str(e), error_block=row["block"])
            row["error"] = str(e)
            report["layers"].append(row)
            return report
        row["output_shape"] = list(out)
        row["params"] = layer.count_params(shape)
        row["macs"] = layer.macs(shape)
        if hasattr(layer, "kernel_size") or hasattr(layer, "pool_size"):
            k = getattr(layer, "kernel_size", None) or layer.pool_size  # type: ignore[attr-defined]
            rf += (k - 1) * jump
            jump *= layer.stride  # type: ignore[attr-defined]
            row["receptive_field"] = rf
            if len(shape) == 3:
                pad = getattr(layer, "padding", 0)
                for axis, size in (("height", shape[1]), ("width", shape[2])):
                    leftover = (size + 2 * pad - k) % layer.stride  # type: ignore[attr-defined]
                    if leftover:
                        report["warnings"].append(
                            f"{layer.label}: stride {layer.stride} does not tile the {axis} "  # type: ignore[attr-defined]
                            f"evenly; the last {leftover} pixel(s) are ignored."
                        )
                        break
        report["total_params"] += row["params"]
        report["total_macs"] += row["macs"]
        report["layers"].append(row)
        shape = out
    if report["total_params"] > 2_000_000:
        report["warnings"].append("More than 2M parameters: training will be very slow in pure NumPy.")
    return report


# ---------------------------------------------------------------- the model
class Sequential:
    """A stack of layers with forward / backward and parameter access."""

    def __init__(self, layers: List[Layer], input_shape: Shape, seed: int = 0, dtype=np.float32):
        self.layers = layers
        self.input_shape = tuple(input_shape)
        self.dtype = dtype
        self.seed = seed
        rng = np.random.default_rng(seed)
        shape = self.input_shape
        for layer in layers:
            layer.build(shape, rng, dtype)
            shape = layer.out_shape
        self.num_classes = shape[0]

    # ----- construction helpers
    @classmethod
    def from_blocks(cls, blocks, input_shape, num_classes, seed=0, init="he", dtype=np.float32):
        report = analyze_architecture(blocks, input_shape, num_classes)
        if not report["ok"]:
            raise ShapeError(report["error"])
        return cls(expand_blocks(blocks, num_classes, init), input_shape, seed, dtype)

    # ----- compute
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        x = x.astype(self.dtype, copy=False)
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def loss_and_backward(self, x, y, loss=None) -> Tuple[float, np.ndarray]:
        """Forward + loss + full backward pass.  Returns (loss, probabilities).

        With softmax + cross-entropy we start the backward pass from the fused
        gradient (p - y)/N; any other pairing goes through Softmax.backward.
        """
        loss = loss or CategoricalCrossEntropy()
        probs = self.forward(x, training=True)
        value = loss.forward(probs, y)
        if isinstance(loss, CategoricalCrossEntropy) and isinstance(self.layers[-1], Softmax):
            d = loss.fused_logit_grad(probs, y)
            for layer in reversed(self.layers[:-1]):
                d = layer.backward(d)
        else:
            self.backward(loss.backward(probs, y))
        return value, probs

    def predict_proba(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        out = [self.forward(x[i:i + batch_size], training=False) for i in range(0, len(x), batch_size)]
        return np.concatenate(out, axis=0)

    def predict(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        return self.predict_proba(x, batch_size).argmax(axis=1)

    def trace(self, x: np.ndarray) -> List[Tuple[Layer, np.ndarray]]:
        """Forward pass that keeps every intermediate tensor (for visualisation)."""
        outs = []
        a = x.astype(self.dtype, copy=False)
        for layer in self.layers:
            a = layer.forward(a, training=False)
            outs.append((layer, a))
        return outs

    # ----- parameters
    def params(self) -> List[np.ndarray]:
        return [p for l in self.layers for p in l.params()]

    def grads(self) -> List[np.ndarray]:
        return [g for l in self.layers for g in l.grads()]

    def n_params(self) -> int:
        return int(sum(l.n_params() for l in self.layers))

    def get_state(self) -> Dict[str, np.ndarray]:
        state = {}
        for i, l in enumerate(self.layers):
            for name, arr in l.state().items():
                state[f"{i}.{name}"] = arr.copy()
        return state

    def set_state(self, state: Dict[str, np.ndarray]) -> None:
        for i, l in enumerate(self.layers):
            sub = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith(f"{i}.")}
            if sub:
                l.load_state(sub)

    def summary(self) -> List[Dict[str, Any]]:
        rows = []
        for l in self.layers:
            rows.append({
                "layer": l.label, "type": l.kind, "input_shape": list(l.input_shape),
                "output_shape": list(l.out_shape), "params": l.n_params(),
            })
        return rows
