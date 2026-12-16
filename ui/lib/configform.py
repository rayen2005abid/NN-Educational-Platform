"""Optimizer / hyper-parameter form shared by the Quest and Lab pages."""
from typing import Any, Dict, Optional

import streamlit as st


def training_form(key: str, cat: Dict[str, Any], tb: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Returns the training part of a run config.  ``tb`` is a quest toolbox (None = everything allowed)."""
    opts = (tb or {}).get("optimizers") or list(cat["optimizers"])
    max_epochs = (tb or {}).get("max_epochs", cat["epochs_max"])
    wd_ok = True if tb is None else tb.get("weight_decay", False)
    init_ok = True if tb is None else tb.get("init", False)

    c1, c2, c3 = st.columns(3)
    opt = c1.selectbox("Optimizer", opts, key=f"{key}_opt", format_func=lambda o: cat["optimizers"][o]["title"])
    spec = cat["optimizers"][opt]
    lr = c2.number_input("Learning rate", min_value=1e-5, max_value=5.0, value=float(spec["lr"]), format="%.5f",
                         step=float(spec["lr"]) / 2, key=f"{key}_lr_{opt}")
    epochs = int(c3.number_input("Epochs", 1, int(max_epochs), min(int(max_epochs), 6), key=f"{key}_ep"))
    c4, c5, c6 = st.columns(3)
    batch = int(c4.select_slider("Batch size", [8, 16, 32, 64, 128, 256], value=32, key=f"{key}_bs"))
    seed = int(c5.number_input("Random seed", 0, 9999, 0, key=f"{key}_seed",
                               help="Same seed → same initial weights and same batch order."))
    wd = c6.number_input("Weight decay (L2)", 0.0, 0.5, 0.0, format="%.4f", step=0.0005, key=f"{key}_wd",
                         disabled=not wd_ok, help="Locked until you clear Pooling Trials." if not wd_ok else None)
    init = "he"
    if init_ok:
        init = st.selectbox("Weight initialisation", cat["initializers"], key=f"{key}_init",
                            help="He suits ReLU, Xavier suits tanh/sigmoid, 'small' is the naive baseline.")
    extra: Dict[str, Any] = {}
    if spec["params"]:
        with st.expander(f"{spec['title']} parameters"):
            cols = st.columns(len(spec["params"]))
            for col, (p, default) in zip(cols, spec["params"].items()):
                extra[p] = col.number_input(p, value=float(default), format="%.6g", key=f"{key}_{opt}_{p}")
    return {"optimizer": opt, "lr": float(lr), "epochs": epochs, "batch_size": batch, "seed": seed,
            "weight_decay": float(wd), "init": init, "optimizer_params": extra}
