"""Look inside a trained network: filters, feature maps, activations, predictions."""
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Body, HTTPException

from .util import get_finished_job, json_safe

router = APIRouter(prefix="/inspect", tags=["inspection"])


def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(a)


@router.get("/{job_id}/filters")
def filters(job_id: str, max_filters: int = 32):
    """Learned convolution kernels of every Conv layer (each normalised to 0-1 for display)."""
    job = get_finished_job(job_id)
    out = []
    for i, layer in enumerate(job.model.layers):
        if layer.kind != "conv":
            continue
        W = layer.W[:max_filters]                       # (F, C, k, k)
        out.append({
            "layer_index": i, "label": layer.label, "n_filters": int(layer.W.shape[0]),
            "in_channels": int(layer.W.shape[1]), "kernel": int(layer.W.shape[2]),
            "filters": [np.round(_norm01(w), 3).tolist() for w in W],
            "raw_range": [float(layer.W.min()), float(layer.W.max())],
        })
    return json_safe({"layers": out})


def _layer_dump(layer, idx: int, a: np.ndarray, max_channels: int) -> Dict[str, Any]:
    row = {"layer_index": idx, "label": layer.label, "type": layer.kind, "shape": list(a.shape[1:])}
    sample = a[0]
    if sample.ndim == 3:
        row["kind"] = "maps"
        row["n_channels"] = int(sample.shape[0])
        row["maps"] = [np.round(m, 3).tolist() for m in sample[:max_channels]]
        row["stats"] = {"min": float(sample.min()), "max": float(sample.max()), "mean": float(sample.mean()),
                        "zero_frac": float((sample == 0).mean())}
    else:
        row["kind"] = "vector"
        row["values"] = np.round(sample[:128], 4).tolist()
        row["stats"] = {"min": float(sample.min()), "max": float(sample.max()), "mean": float(sample.mean())}
    return row


@router.post("/{job_id}/activations")
def activations(job_id: str, body: Dict[str, Any] = Body(...)):
    """Forward one image through the trained net, keeping every intermediate tensor.

    Body: ``{split: "test"|"val"|"train", index: int}`` *or* ``{image: [[...]]}``
    (H x W or C x H x W, values in 0..1).
    """
    job = get_finished_job(job_id)
    ds, model = job.dataset, job.model
    true_label: Optional[int] = None
    if body.get("image") is not None:
        img = np.asarray(body["image"], dtype=np.float32)
        if img.ndim == 2:
            img = img[None]
        if tuple(img.shape) != tuple(ds.input_shape):
            raise HTTPException(400, f"Image shape {tuple(img.shape)} does not match the network input "
                                     f"{tuple(ds.input_shape)} (channels, height, width).")
        x = img[None]
    else:
        split = body.get("split", "test")
        X, y = {"test": (ds.X_test, ds.y_test), "val": (ds.X_val, ds.y_val), "train": (ds.X_train, ds.y_train)}[split]
        i = int(body.get("index", 0)) % len(X)
        x, true_label = X[i:i + 1], int(y[i])
    max_ch = int(body.get("max_channels", 16))
    trace = model.trace(x)
    probs = trace[-1][1][0]
    layers: List[Dict[str, Any]] = [{
        "layer_index": -1, "label": "Input", "type": "input", "kind": "maps", "shape": list(x.shape[1:]),
        "n_channels": int(x.shape[1]), "maps": [np.round(m, 3).tolist() for m in x[0][:max_ch]],
        "stats": {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean())},
    }]
    for i, (layer, a) in enumerate(trace):
        layers.append(_layer_dump(layer, i, a, max_ch))
    return json_safe({
        "image": np.round(x[0], 3).tolist(), "true_label": true_label,
        "true_name": ds.class_names[true_label] if true_label is not None else None,
        "pred": int(probs.argmax()), "pred_name": ds.class_names[int(probs.argmax())],
        "probs": probs.tolist(), "class_names": ds.class_names, "layers": layers,
    })


demo = APIRouter(prefix="/demo", tags=["demo"])


@demo.post("/convolve")
def demo_convolve(body: Dict[str, Any] = Body(...)):
    """Run the engine's own Conv2D forward pass with a hand-written kernel (Codex playground).

    Body: ``{image: HxW, kernel: kxk, stride, padding}``.  Also returns the window and the
    arithmetic of one chosen output cell so the learner can follow every multiplication.
    """
    from cnn.layers import Conv2D
    img = np.asarray(body["image"], dtype=np.float64)
    ker = np.asarray(body["kernel"], dtype=np.float64)
    if img.ndim != 2 or ker.ndim != 2 or ker.shape[0] != ker.shape[1]:
        raise HTTPException(400, "image must be H x W and kernel must be k x k.")
    stride, pad = int(body.get("stride", 1)), int(body.get("padding", 0))
    layer = Conv2D(1, ker.shape[0], stride, pad)
    try:
        layer.build((1,) + img.shape, np.random.default_rng(0), np.float64)
    except Exception as e:
        raise HTTPException(400, str(e))
    layer.W[0, 0] = ker
    layer.b[:] = 0.0
    out = layer.forward(img[None, None])[0, 0]
    cell = body.get("cell") or [0, 0]
    cy, cx = min(int(cell[0]), out.shape[0] - 1), min(int(cell[1]), out.shape[1] - 1)
    xp = np.pad(img, pad)
    k = ker.shape[0]
    win = xp[cy * stride:cy * stride + k, cx * stride:cx * stride + k]
    return json_safe({"output": np.round(out, 4), "cell": [cy, cx], "window": np.round(win, 4),
                      "products": np.round(win * ker, 4), "value": float((win * ker).sum()),
                      "out_shape": list(out.shape)})


@demo.post("/pool")
def demo_pool(body: Dict[str, Any] = Body(...)):
    from cnn.layers import AvgPool2D, MaxPool2D, MinPool2D
    img = np.asarray(body["image"], dtype=np.float64)
    cls = {"max": MaxPool2D, "min": MinPool2D, "avg": AvgPool2D}.get(body.get("mode", "max"))
    if cls is None or img.ndim != 2:
        raise HTTPException(400, "mode must be max|min|avg and image H x W.")
    size = int(body.get("pool_size", 2))
    layer = cls(size, int(body.get("stride") or size))
    try:
        layer.build((1,) + img.shape, np.random.default_rng(0), np.float64)
    except Exception as e:
        raise HTTPException(400, str(e))
    return json_safe({"output": np.round(layer.forward(img[None, None])[0, 0], 4)})


@router.get("/{job_id}/errors")
def misclassified(job_id: str, limit: int = 12):
    """Test images the network got wrong (great for learning from mistakes)."""
    job = get_finished_job(job_id)
    ds, model = job.dataset, job.model
    probs = model.predict_proba(ds.X_test)
    pred = probs.argmax(axis=1)
    wrong = np.where(pred != ds.y_test)[0][:limit]
    return json_safe({"n_wrong": int((pred != ds.y_test).sum()), "items": [{
        "index": int(i), "true": ds.class_names[int(ds.y_test[i])], "pred": ds.class_names[int(pred[i])],
        "confidence": float(probs[i, pred[i]]), "image": np.round(ds.X_test[i], 3).tolist(),
    } for i in wrong]})
