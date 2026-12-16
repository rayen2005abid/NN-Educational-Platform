"""Mini-batch training loop and evaluation helpers."""
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .losses import CategoricalCrossEntropy, get_loss
from .model import Sequential
from .optimizers import Optimizer


def evaluate(model: Sequential, X: np.ndarray, y: np.ndarray, loss=None, batch_size: int = 256):
    """Return (mean loss, accuracy) without touching the weights."""
    loss = loss or CategoricalCrossEntropy()
    total, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        xb, yb = X[i:i + batch_size], y[i:i + batch_size]
        p = model.forward(xb, training=False)
        total += loss.forward(p, yb) * len(xb)
        correct += int((p.argmax(axis=1) == yb).sum())
    n = max(len(X), 1)
    return total / n, correct / n


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true.astype(int), y_pred.astype(int)), 1)
    return cm


class StopTraining(Exception):
    pass


def fit(
    model: Sequential,
    optimizer: Optimizer,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
    epochs: int = 5,
    batch_size: int = 32,
    loss: str = "cross_entropy",
    seed: int = 0,
    on_epoch: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_batch: Optional[Callable[[int, int, int, float], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    snapshot_every: int = 0,
    on_snapshot: Optional[Callable[[int, Sequential], None]] = None,
) -> Dict[str, List[float]]:
    """Train ``model`` in place and return the learning-curve history.

    Training metrics are running averages over the epoch's mini-batches (no
    extra pass over the data).  The shuffling uses a dedicated generator, so
    the same seed gives the same batches whatever else happens in the process.
    """
    loss_fn = get_loss(loss)
    rng = np.random.default_rng(seed)
    n = len(X_train)
    history: Dict[str, List[float]] = {
        "epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "time": [],
    }
    t0 = time.perf_counter()
    n_batches = (n + batch_size - 1) // batch_size

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        run_loss, run_correct, seen = 0.0, 0, 0
        stopped = False
        for b in range(n_batches):
            if should_stop and should_stop():
                stopped = True
                break
            idx = order[b * batch_size:(b + 1) * batch_size]
            xb, yb = X_train[idx], y_train[idx]
            value, probs = model.loss_and_backward(xb, yb, loss_fn)
            if not np.isfinite(value):
                raise FloatingPointError(
                    "The loss became NaN/inf: the learning rate is too high for this setup."
                )
            optimizer.step(model.params(), model.grads())
            run_loss += value * len(idx)
            run_correct += int((probs.argmax(axis=1) == yb).sum())
            seen += len(idx)
            if on_batch:
                on_batch(epoch, b + 1, n_batches, value)
        if seen == 0:          # stopped before the first batch of this epoch
            break
        history["epoch"].append(epoch)
        history["train_loss"].append(run_loss / seen)
        history["train_acc"].append(run_correct / seen)
        if X_val is not None and len(X_val):
            vl, va = evaluate(model, X_val, y_val, loss_fn)
        else:
            vl, va = float("nan"), float("nan")
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        history["time"].append(time.perf_counter() - t0)
        if snapshot_every and on_snapshot and (epoch % snapshot_every == 0 or epoch == 1):
            on_snapshot(epoch, model)
        if on_epoch:
            on_epoch({k: v[-1] for k, v in history.items()})
        if stopped:
            break
    return history
