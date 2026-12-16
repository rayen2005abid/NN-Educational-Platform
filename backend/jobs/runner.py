"""Executes one training run end to end and summarises it.

A *run config* is a plain dict (JSON friendly):

    dataset, n_train, shift, noise, data_seed     -> which images
    blocks                                        -> CNN architecture (see cnn.model)
    optimizer, lr, weight_decay, optimizer_params -> how it learns
    epochs, batch_size, seed, init, loss          -> training schedule

Everything the experiments need to hold constant (seed, data split, init) is
an explicit field here, so "change one factor, keep the rest identical" is
literally "copy the config and edit one key".
"""
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from cnn import Sequential, analyze_architecture, confusion_matrix, evaluate, fit, make_optimizer
from cnn.optimizers import DEFAULT_LR
from imgdata import get_dataset

DEFAULTS: Dict[str, Any] = {
    "dataset": "shapes", "n_train": None, "shift": 3, "noise": 0.15, "data_seed": 0,
    "blocks": [], "optimizer": "adam", "lr": None, "weight_decay": 0.0, "optimizer_params": {},
    "epochs": 5, "batch_size": 32, "seed": 0, "init": "he", "loss": "cross_entropy",
}

OPT_PARAMS = {
    "gd": [], "momentum": ["momentum"], "rmsprop": ["rho", "eps"], "adam": ["beta1", "beta2", "eps"],
}

# Rough throughput of this NumPy engine (multiply-accumulates per second, fwd+bwd counted x3).
MACS_PER_SECOND = 2.6e8
MAX_COMPUTE_SECONDS = 240
MAX_EPOCHS = 60


class RunRejected(ValueError):
    """The requested run is invalid or too expensive."""


def normalise(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = {**DEFAULTS, **{k: v for k, v in cfg.items() if v is not None or k in ("n_train", "lr")}}
    out["lr"] = out["lr"] if out["lr"] else DEFAULT_LR.get(out["optimizer"], 0.01)
    allowed = OPT_PARAMS.get(out["optimizer"], [])
    out["optimizer_params"] = {k: v for k, v in (out.get("optimizer_params") or {}).items() if k in allowed}
    return out


def load_data(cfg: Dict[str, Any]):
    return get_dataset(cfg["dataset"], n_train=cfg["n_train"], seed=cfg["data_seed"],
                       shift=cfg["shift"], noise=cfg["noise"])


def estimate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Cost estimate used to reject runs that would block the server."""
    cfg = normalise(cfg)
    ds = load_data(cfg)
    rep = analyze_architecture(cfg["blocks"], ds.input_shape, ds.num_classes)
    macs = rep["total_macs"]
    work = 3.0 * macs * len(ds.X_train) * cfg["epochs"]
    return {"report": rep, "seconds": work / MACS_PER_SECOND, "n_train": len(ds.X_train)}


def validate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = normalise(cfg)
    if not 1 <= cfg["epochs"] <= MAX_EPOCHS:
        raise RunRejected(f"Epochs must be between 1 and {MAX_EPOCHS}.")
    if not 4 <= cfg["batch_size"] <= 512:
        raise RunRejected("Batch size must be between 4 and 512.")
    if cfg["lr"] <= 0 or cfg["lr"] > 5:
        raise RunRejected("Learning rate must be in (0, 5].")
    if cfg["optimizer"] not in OPT_PARAMS:
        raise RunRejected(f"Unknown optimizer '{cfg['optimizer']}'.")
    est = estimate(cfg)
    if not est["report"]["ok"]:
        raise RunRejected(est["report"]["error"])
    if est["report"]["total_params"] > 400_000:
        raise RunRejected("Model too large (> 400k parameters) for the in-browser NumPy engine.")
    if est["seconds"] > MAX_COMPUTE_SECONDS:
        raise RunRejected(
            f"This run would take about {est['seconds'] / 60:.1f} min (limit {MAX_COMPUTE_SECONDS // 60} min). "
            f"Reduce epochs, filters or training samples."
        )
    return cfg


def _uses(blocks, kinds) -> bool:
    return any(b.get("type") in kinds for b in blocks)


def execute(
    cfg: Dict[str, Any],
    on_epoch: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_batch: Optional[Callable[[int, int, int, float], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_snapshot: Optional[Callable[[int, Sequential], None]] = None,
):
    """Train and evaluate.  Returns (model, dataset, summary)."""
    cfg = normalise(cfg)
    ds = load_data(cfg)
    model = Sequential.from_blocks(cfg["blocks"], ds.input_shape, ds.num_classes,
                                   seed=cfg["seed"], init=cfg["init"])
    opt = make_optimizer(cfg["optimizer"], lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                         **cfg["optimizer_params"])
    t0 = time.perf_counter()
    history = fit(
        model, opt, ds.X_train, ds.y_train, ds.X_val, ds.y_val,
        epochs=cfg["epochs"], batch_size=cfg["batch_size"], loss=cfg["loss"], seed=cfg["seed"],
        on_epoch=on_epoch, on_batch=on_batch, should_stop=should_stop,
        snapshot_every=1 if on_snapshot else 0, on_snapshot=on_snapshot,
    )
    train_time = time.perf_counter() - t0
    summary = summarise(cfg, model, ds, history, train_time)
    return model, ds, summary


def summarise(cfg, model: Sequential, ds, history, train_time: float) -> Dict[str, Any]:
    from cnn import get_loss
    loss_fn = get_loss(cfg["loss"])
    sub = min(1000, len(ds.X_train))
    tr_loss, tr_acc = evaluate(model, ds.X_train[:sub], ds.y_train[:sub], loss_fn)
    va_loss, va_acc = evaluate(model, ds.X_val, ds.y_val, loss_fn)
    te_loss, te_acc = evaluate(model, ds.X_test, ds.y_test, loss_fn)
    pred = model.predict(ds.X_test)
    cm = confusion_matrix(ds.y_test, pred, ds.num_classes)
    per_class = (np.diag(cm) / np.maximum(cm.sum(axis=1), 1)).tolist()
    va = np.array(history["val_acc"]) if history["val_acc"] else np.array([va_acc])
    best = float(np.nanmax(va)) if len(va) else 0.0
    conv_epoch = int(np.argmax(va >= 0.95 * best)) + 1 if len(va) else 0
    rep = analyze_architecture(cfg["blocks"], ds.input_shape, ds.num_classes)
    return {
        "config": cfg,
        "dataset": ds.info(),
        "history": history,
        "epochs_run": len(history["epoch"]),
        "final": {
            "train_acc": tr_acc, "train_loss": tr_loss, "val_acc": va_acc, "val_loss": va_loss,
            "test_acc": te_acc, "test_loss": te_loss, "gap": tr_acc - va_acc,
            "best_val_acc": best, "convergence_epoch": conv_epoch,
        },
        "n_params": model.n_params(),
        "macs": rep["total_macs"],
        "train_time": train_time,
        "confusion_matrix": cm.tolist(),
        "per_class_acc": per_class,
        "class_names": ds.class_names,
        "architecture": rep,
        "uses": {
            "conv": _uses(cfg["blocks"], {"conv"}),
            "pooling": _uses(cfg["blocks"], {"maxpool", "minpool", "avgpool"}),
            "gap": _uses(cfg["blocks"], {"gap"}),
            "block_types": sorted({b.get("type") for b in cfg["blocks"]}),
        },
    }
