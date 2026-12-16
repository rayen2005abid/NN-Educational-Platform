"""Static description of everything the UI can offer (so the UI hard-codes nothing)."""
from typing import Any, Dict

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from cnn.init import INITIALIZERS
from cnn.optimizers import DEFAULT_LR
from imgdata import DATASET_CATALOG, DatasetUnavailable, get_dataset
from .util import json_safe

router = APIRouter(tags=["catalog"])

BLOCKS = {
    "conv": {"title": "Convolution", "params": {
        "filters": {"min": 1, "max": 64, "default": 8},
        "kernel_size": {"min": 1, "max": 7, "default": 3},
        "stride": {"min": 1, "max": 4, "default": 1},
        "padding": {"choices": ["valid", "same", 1, 2], "default": "same"},
        "activation": {"choices": ["relu", "leaky_relu", "tanh", "sigmoid", "none"], "default": "relu"}}},
    "maxpool": {"title": "Max pooling", "params": {"pool_size": {"min": 1, "max": 6, "default": 2},
                                                    "stride": {"min": 1, "max": 6, "default": 2}}},
    "minpool": {"title": "Min pooling", "params": {"pool_size": {"min": 1, "max": 6, "default": 2},
                                                    "stride": {"min": 1, "max": 6, "default": 2}}},
    "avgpool": {"title": "Average pooling", "params": {"pool_size": {"min": 1, "max": 6, "default": 2},
                                                       "stride": {"min": 1, "max": 6, "default": 2}}},
    "flatten": {"title": "Flatten", "params": {}},
    "gap": {"title": "Global average pooling", "params": {}},
    "dense": {"title": "Fully connected", "params": {
        "units": {"min": 1, "max": 256, "default": 32},
        "activation": {"choices": ["relu", "leaky_relu", "tanh", "sigmoid", "none"], "default": "relu"}}},
}

OPTIMIZERS = {
    "gd": {"title": "Gradient descent", "lr": DEFAULT_LR["gd"], "params": {}},
    "momentum": {"title": "Momentum", "lr": DEFAULT_LR["momentum"], "params": {"momentum": 0.9}},
    "rmsprop": {"title": "RMSprop", "lr": DEFAULT_LR["rmsprop"], "params": {"rho": 0.9, "eps": 1e-8}},
    "adam": {"title": "Adam", "lr": DEFAULT_LR["adam"], "params": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}},
}


@router.get("/catalog")
def catalog() -> Dict[str, Any]:
    return {
        "datasets": DATASET_CATALOG,
        "blocks": BLOCKS,
        "optimizers": OPTIMIZERS,
        "initializers": list(INITIALIZERS),
        "losses": ["cross_entropy", "mse"],
        "epochs_max": 60,
    }


@router.get("/datasets/{name}")
def dataset_info(name: str, n_train: int = Query(None), shift: int = 3, noise: float = 0.15):
    try:
        ds = get_dataset(name, n_train=n_train, shift=shift, noise=noise)
    except DatasetUnavailable as e:
        raise HTTPException(404, str(e))
    return json_safe(ds.info())


@router.get("/datasets/{name}/samples")
def dataset_samples(name: str, per_class: int = 2, n_train: int = Query(None), shift: int = 3, noise: float = 0.15):
    """A few training images per class, for the dataset preview."""
    try:
        ds = get_dataset(name, n_train=n_train, shift=shift, noise=noise)
    except DatasetUnavailable as e:
        raise HTTPException(404, str(e))
    out = []
    for c in range(ds.num_classes):
        idx = np.where(ds.y_train == c)[0][:per_class]
        for i in idx:
            out.append({"label": int(c), "class_name": ds.class_names[c],
                        "image": np.round(ds.X_train[i], 3).tolist()})
    return json_safe({"info": ds.info(), "samples": out})
