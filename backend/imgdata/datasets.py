"""Image datasets for the CNN platform.

Every dataset is returned as NCHW float32 in [0, 1] plus integer labels.  The
*platform never assumes a shape*: height, width, channels and the number of
classes are read from the arrays (``Dataset.input_shape`` / ``num_classes``).

Built-in sources
  * ``mnist``      28x28x1, 10 digits (downloaded once, cached on disk)
  * ``shapes``     16x16x1, 4 shapes  (generated; fast, ideal for quick levels)
  * ``shapes_rgb`` 16x16x3, 4 shapes in random colours (proves multi-channel support)
  * ``custom``     any ``.npz`` with arrays ``X`` (N,H,W[,C]) and ``y`` (N,)
"""
import gzip
import io
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"

MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
MNIST_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]


class DatasetUnavailable(RuntimeError):
    pass


@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: List[str]
    description: str = ""
    meta: Dict = field(default_factory=dict)

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return tuple(self.X_train.shape[1:])  # (C, H, W)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def info(self) -> Dict:
        c, h, w = self.input_shape
        return {
            "name": self.name, "channels": c, "height": h, "width": w,
            "num_classes": self.num_classes, "class_names": self.class_names,
            "n_train": len(self.X_train), "n_val": len(self.X_val), "n_test": len(self.X_test),
            "description": self.description, **self.meta,
        }


# --------------------------------------------------------------- splitting
def stratified_split(
    y: np.ndarray, fractions: Tuple[float, float, float], rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index arrays (train, val, test) keeping class proportions in every split."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.")
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        n_va = int(round(len(idx) * fractions[1]))
        n_te = int(round(len(idx) * fractions[2]))
        te.append(idx[:n_te])
        va.append(idx[n_te:n_te + n_va])
        tr.append(idx[n_te + n_va:])
    cat = lambda parts: rng.permutation(np.concatenate(parts))
    return cat(tr), cat(va), cat(te)


def split_arrays(X, y, class_names, name, fractions=(0.7, 0.15, 0.15), seed=0, description="", meta=None) -> Dataset:
    rng = np.random.default_rng(seed)
    tr, va, te = stratified_split(y, fractions, rng)
    return Dataset(name, X[tr], y[tr], X[va], y[va], X[te], y[te], class_names, description, meta or {})


# ------------------------------------------------------------ synthetic data
SHAPE_NAMES = ["circle", "square", "triangle", "cross"]


def _draw_shape(kind: int, size: int, cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dy, dx = yy - cy, xx - cx
    if kind == 0:      # circle
        m = dx ** 2 + dy ** 2 <= r ** 2
    elif kind == 1:    # square
        m = (np.abs(dx) <= r * 0.85) & (np.abs(dy) <= r * 0.85)
    elif kind == 2:    # triangle pointing up
        t = (dy + r) / (2 * r)
        m = (dy >= -r) & (dy <= r) & (np.abs(dx) <= t * r)
    else:              # plus / cross
        m = ((np.abs(dx) <= 1.0) & (np.abs(dy) <= r)) | ((np.abs(dy) <= 1.0) & (np.abs(dx) <= r))
    return m.astype(np.float32)


def make_shapes(n: int = 1600, size: int = 16, channels: int = 1, shift: int = 3,
                noise: float = 0.15, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Random shapes at random positions/sizes with Gaussian pixel noise.

    ``shift`` is the maximum translation in pixels: translation is exactly what
    convolutions handle better than fully connected layers.
    """
    rng = np.random.default_rng(seed)
    y = np.arange(n) % len(SHAPE_NAMES)
    rng.shuffle(y)
    X = np.zeros((n, channels, size, size), dtype=np.float32)
    mid = (size - 1) / 2
    for i in range(n):
        r = rng.uniform(size * 0.22, size * 0.32)
        cy = mid + rng.uniform(-shift, shift)
        cx = mid + rng.uniform(-shift, shift)
        img = _draw_shape(int(y[i]), size, cy, cx, r)
        if channels == 1:
            X[i, 0] = img * rng.uniform(0.7, 1.0)
        else:
            colour = rng.uniform(0.3, 1.0, size=channels)
            X[i] = img[None] * colour[:, None, None]
    X += rng.normal(0, noise, X.shape).astype(np.float32)
    return np.clip(X, 0.0, 1.0), y.astype(np.int64)


# --------------------------------------------------------------------- MNIST
def _download(fname: str) -> bytes:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / fname
    if path.exists():
        return path.read_bytes()
    last = None
    for base in MNIST_MIRRORS:
        try:
            with urllib.request.urlopen(base + fname, timeout=30) as r:
                data = r.read()
            path.write_bytes(data)
            return data
        except Exception as e:  # try the next mirror
            last = e
    raise DatasetUnavailable(f"Could not download MNIST ({last}). Check your connection.")


def _parse_idx(raw: bytes) -> np.ndarray:
    buf = gzip.decompress(raw)
    magic = int.from_bytes(buf[:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(buf[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(buf, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist_raw() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = _parse_idx(_download(MNIST_FILES["train_x"]))
    ys = _parse_idx(_download(MNIST_FILES["train_y"]))
    xt = _parse_idx(_download(MNIST_FILES["test_x"]))
    yt = _parse_idx(_download(MNIST_FILES["test_y"]))
    return xs, ys, xt, yt


def load_mnist(n_train: int = 3000, n_val: int = 500, n_test: int = 1000, seed: int = 0) -> Dataset:
    """Class-balanced MNIST subset (the full set is too slow for a NumPy CNN demo)."""
    xs, ys, xt, yt = load_mnist_raw()
    rng = np.random.default_rng(seed)

    def pick(x, y, n):
        per = max(1, n // 10)
        idx = np.concatenate([rng.permutation(np.where(y == c)[0])[:per] for c in range(10)])
        idx = rng.permutation(idx)
        return (x[idx].astype(np.float32) / 255.0)[:, None], y[idx].astype(np.int64)

    Xtr, ytr = pick(xs[:50000], ys[:50000], n_train)
    Xva, yva = pick(xs[50000:], ys[50000:], n_val)
    Xte, yte = pick(xt, yt, n_test)
    return Dataset(
        "mnist", Xtr, ytr, Xva, yva, Xte, yte, [str(i) for i in range(10)],
        "Handwritten digits 0-9, 28x28 grayscale.", {"source": "MNIST"},
    )


# ----------------------------------------------------------------- registry
def load_custom_npz(path: str, name: str = "custom", seed: int = 0) -> Dataset:
    data = np.load(path, allow_pickle=False)
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int64)
    if X.ndim == 3:
        X = X[:, None]
    elif X.ndim == 4 and X.shape[-1] in (1, 3, 4) and X.shape[1] not in (1, 3, 4):
        X = X.transpose(0, 3, 1, 2)          # NHWC -> NCHW
    if X.max() > 1.5:
        X = X / 255.0
    classes = [str(c) for c in np.unique(y)]
    remap = {c: i for i, c in enumerate(np.unique(y))}
    y = np.array([remap[v] for v in y], dtype=np.int64)
    return split_arrays(X, y, classes, name, seed=seed, description="User-supplied dataset.")


DATASET_CATALOG = {
    "shapes": {"title": "Shapes (16x16, gray)", "description": "4 shapes at random positions. Quick to train."},
    "shapes_rgb": {"title": "Shapes RGB (16x16, colour)", "description": "Same shapes, 3 colour channels."},
    "mnist": {"title": "MNIST digits (28x28, gray)", "description": "The classic handwritten digits (subset)."},
}

_cache: Dict[Tuple, Dataset] = {}


def get_dataset(name: str, n_train: Optional[int] = None, seed: int = 0, shift: int = 3,
                noise: float = 0.15, n_val: Optional[int] = None, n_test: Optional[int] = None) -> Dataset:
    """Load (and memoise) a dataset.  ``n_train`` caps the training-set size."""
    key = (name, n_train, seed, shift, noise, n_val, n_test)
    if key in _cache:
        return _cache[key]
    if name == "mnist":
        ds = load_mnist(n_train or 3000, n_val or 500, n_test or 1000, seed)
    elif name in ("shapes", "shapes_rgb"):
        ch = 3 if name == "shapes_rgb" else 1
        total = (n_train or 1200) + (n_val or 300) + (n_test or 300)
        X, y = make_shapes(total, 16, ch, shift, noise, seed)
        ds = split_arrays(
            X, y, SHAPE_NAMES, name,
            fractions=((n_train or 1200) / total, (n_val or 300) / total, (n_test or 300) / total),
            seed=seed, description=DATASET_CATALOG[name]["description"], meta={"source": "generated"},
        )
        if n_train:
            ds.X_train, ds.y_train = ds.X_train[:n_train], ds.y_train[:n_train]
    else:
        raise DatasetUnavailable(f"Unknown dataset '{name}'. Available: {list(DATASET_CATALOG)}.")
    if len(_cache) > 6:
        _cache.pop(next(iter(_cache)))
    _cache[key] = ds
    return ds
