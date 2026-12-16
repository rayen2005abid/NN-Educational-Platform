"""Controlled experiments: vary exactly ONE factor, keep everything else identical.

``apply_factor(base_cfg, factor, value)`` returns a copy of the run config in
which only that factor differs.  Seed, data split, initial weights (same seed),
epochs and batch order are inherited from the base config.
"""
import copy
from typing import Any, Dict, List

from cnn.optimizers import DEFAULT_LR

POOLS = ("maxpool", "minpool", "avgpool")

FACTORS: Dict[str, Dict[str, Any]] = {
    "optimizer": {"title": "Optimizer", "values": ["gd", "momentum", "rmsprop", "adam"],
                  "note": "Each optimizer uses its own recommended learning rate (set 'same_lr' to keep the base lr)."},
    "lr": {"title": "Learning rate", "values": [0.0003, 0.001, 0.003, 0.01, 0.03]},
    "batch_size": {"title": "Batch size", "values": [8, 16, 32, 64, 128]},
    "epochs": {"title": "Number of epochs", "values": [2, 4, 8, 12]},
    "weight_decay": {"title": "Weight decay (L2)", "values": [0.0, 0.0003, 0.001, 0.01]},
    "init": {"title": "Weight initialisation", "values": ["he", "xavier", "small"]},
    "pooling": {"title": "Pooling type", "values": ["maxpool", "avgpool", "minpool", "none"]},
    "kernel_size": {"title": "Kernel size", "values": [1, 3, 5]},
    "filters": {"title": "Filters per conv layer", "values": [2, 4, 8, 16]},
    "depth": {"title": "Number of conv+pool blocks", "values": [1, 2, 3]},
    "head": {"title": "Flatten vs Global Average Pooling", "values": ["flatten", "gap"]},
    "activation": {"title": "Activation function", "values": ["relu", "leaky_relu", "tanh", "sigmoid"]},
}


def apply_factor(base: Dict[str, Any], factor: str, value: Any, same_lr: bool = False) -> Dict[str, Any]:
    cfg = copy.deepcopy(base)
    blocks: List[Dict[str, Any]] = cfg["blocks"]
    if factor == "optimizer":
        cfg["optimizer"] = value
        cfg["optimizer_params"] = {}
        if not same_lr:
            cfg["lr"] = DEFAULT_LR[value]
    elif factor in ("lr", "batch_size", "epochs", "weight_decay", "init"):
        cfg[factor] = value
    elif factor == "pooling":
        if value == "none":
            cfg["blocks"] = [b for b in blocks if b["type"] not in POOLS]
        else:
            for b in blocks:
                if b["type"] in POOLS:
                    b["type"] = value
    elif factor == "kernel_size":
        for b in blocks:
            if b["type"] == "conv":
                b["kernel_size"] = int(value)
                b["padding"] = "same"
    elif factor == "filters":
        for b in blocks:
            if b["type"] == "conv":
                b["filters"] = int(value)
    elif factor == "activation":
        for b in blocks:
            if b["type"] in ("conv", "dense"):
                b["activation"] = value
    elif factor == "head":
        for b in blocks:
            if b["type"] in ("flatten", "gap"):
                b["type"] = value
    elif factor == "depth":
        first_conv = next((b for b in blocks if b["type"] == "conv"), None)
        pool = next((b for b in blocks if b["type"] in POOLS), {"type": "maxpool", "pool_size": 2})
        head = [b for b in blocks if b["type"] in ("flatten", "gap")] or [{"type": "flatten"}]
        if first_conv is None:
            raise ValueError("Depth experiments need at least one Conv block in the base architecture.")
        new: List[Dict[str, Any]] = []
        f = int(first_conv.get("filters", 8))
        for i in range(int(value)):
            c = copy.deepcopy(first_conv)
            c["filters"] = f * (2 ** i)
            new += [c, copy.deepcopy(pool)]
        cfg["blocks"] = new + head[:1]
    else:
        raise ValueError(f"Unknown factor '{factor}'. Choose from {list(FACTORS)}.")
    return cfg
