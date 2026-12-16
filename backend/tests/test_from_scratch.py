"""Guards the course rule: no framework, library convolution/pooling, optimizer or autodiff in the engine."""
import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "cnn"
FORBIDDEN = {"torch", "tensorflow", "keras", "jax", "sklearn", "scipy", "cv2", "skimage", "theano", "mxnet",
             "autograd", "numba", "paddle", "onnx", "tensorflow_datasets", "torchvision"}
# numpy attributes that would be a shortcut for a layer: sliding windows / library convolution
FORBIDDEN_NUMPY_ATTRS = {"convolve", "correlate", "sliding_window_view", "as_strided"}


def _py_files():
    return [p for p in ENGINE.rglob("*.py")]


def test_engine_imports_only_stdlib_and_numpy():
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [(node.module or "").split(".")[0]]
            else:
                continue
            bad = set(mods) & FORBIDDEN
            assert not bad, f"{path.name} imports forbidden library {bad}"


def test_no_numpy_convolution_shortcuts():
    for path in _py_files():
        if path.name == "test_from_scratch.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NUMPY_ATTRS:
                raise AssertionError(f"{path.name}:{node.lineno} uses numpy shortcut '{node.attr}'")
