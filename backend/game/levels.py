"""Quest definitions and server-side evaluation.

The game never trusts the browser: a quest run is started with a ``level_id``,
the server forces the quest's dataset, enforces its toolbox (allowed blocks and
optimizers, epoch budget, fixed architecture) and judges the *real* metrics of
the finished run.
"""
from typing import Any, Dict, List, Optional

ALL_BLOCKS = ["flatten", "dense", "conv", "maxpool", "minpool", "avgpool", "gap"]
ALL_OPTIMIZERS = ["gd", "momentum", "rmsprop", "adam"]

RANKS = [
    (0, "Apprentice Smith"),
    (150, "Forge Journeyman"),
    (400, "Vision Engineer"),
    (800, "Network Architect"),
    (1300, "Grandmaster of the Forge"),
]

LEVELS: List[Dict[str, Any]] = [
    {
        "id": 1, "key": "awakening", "name": "The Awakening", "icon": "👁️", "color": "#00f5ff",
        "story": ("The Forge is dark. Your first creation has no eyes yet, only a flat list of pixels. "
                  "Teach it to tell a circle, a square, a triangle and a cross using nothing but "
                  "fully connected layers."),
        "codex": ["flatten", "dense", "softmax"],
        "dataset": {"dataset": "shapes", "n_train": 800, "shift": 3, "noise": 0.15},
        "toolbox": {"blocks": ["flatten", "dense"], "optimizers": ["gd", "momentum"], "max_epochs": 10,
                    "weight_decay": False, "init": False},
        "primary": {"metric": "test_acc", "label": "Test accuracy", "op": ">=", "tiers": [0.60, 0.72, 0.82], "fmt": "pct"},
        "gates": [],
        "xp": 100, "unlocks": ["conv", "maxpool"],
        "hint": "Start with Flatten → Dense 32 (ReLU). With plain gradient descent use a learning rate near 0.1.",
        "starter": [{"type": "flatten"}, {"type": "dense", "units": 32, "activation": "relu"}],
    },
    {
        "id": 2, "key": "convolution", "name": "Convolution Crucible", "icon": "🔥", "color": "#ff6b2b",
        "story": ("The shapes now wander around the canvas. A flat network must relearn every position — "
                  "but a convolution slides one small filter everywhere. Forge your first eyes!"),
        "codex": ["conv", "maxpool", "receptive_field"],
        "dataset": {"dataset": "shapes", "n_train": 800, "shift": 4, "noise": 0.2},
        "toolbox": {"blocks": ["flatten", "dense", "conv", "maxpool"], "optimizers": ["gd", "momentum", "adam"],
                    "max_epochs": 8, "weight_decay": False, "init": False},
        "primary": {"metric": "test_acc", "label": "Test accuracy", "op": ">=", "tiers": [0.70, 0.80, 0.88], "fmt": "pct"},
        "gates": [{"metric": "uses_conv", "op": ">=", "value": 1, "label": "Use at least one Conv layer"}],
        "xp": 150, "unlocks": ["minpool", "avgpool", "gap"],
        "hint": "Conv 3x3 ×8 (same padding, ReLU) → MaxPool 2 → Flatten. Adam learns fast here.",
        "starter": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
    },
    {
        "id": 3, "key": "pooling", "name": "Pooling Trials", "icon": "🌊", "color": "#38bdf8",
        "story": ("Noise floods the Forge. Pooling squeezes each region into one number — but which? "
                  "Max keeps the strongest signal, Average smooths, Min keeps the weakest. "
                  "Be efficient: the Guild rewards small, light networks."),
        "codex": ["maxpool", "avgpool", "minpool", "gap"],
        "dataset": {"dataset": "shapes", "n_train": 800, "shift": 3, "noise": 0.2},
        "toolbox": {"blocks": ALL_BLOCKS, "optimizers": ["gd", "momentum", "adam", "rmsprop"],
                    "max_epochs": 8, "weight_decay": False, "init": False},
        "primary": {"metric": "n_params", "label": "Parameters (lower is better)", "op": "<=",
                    "tiers": [3000, 1500, 900], "fmt": "int"},
        "gates": [
            {"metric": "test_acc", "op": ">=", "value": 0.85, "label": "Test accuracy ≥ 85%"},
            {"metric": "uses_pooling", "op": ">=", "value": 1, "label": "Use a pooling layer"},
        ],
        "xp": 200, "unlocks": ["optimizers"],
        "hint": "Bigger is not better: two small Conv+MaxPool stages (4 then 8 filters) already reach ~92% with under 900 parameters.",
        "starter": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
    },
    {
        "id": 4, "key": "optimizer", "name": "Optimizer Arena", "icon": "⚡", "color": "#facc15",
        "story": ("The architecture is fixed by the Guild. You have only 3 epochs before the arena "
                  "closes. Which optimizer descends the loss valley fastest, and with what step size?"),
        "codex": ["gd", "momentum", "rmsprop", "adam"],
        "dataset": {"dataset": "shapes", "n_train": 800, "shift": 3, "noise": 0.2},
        "toolbox": {"blocks": [], "optimizers": ALL_OPTIMIZERS, "max_epochs": 3, "weight_decay": False,
                    "init": False,
                    "fixed_blocks": [
                        {"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                        {"type": "maxpool", "pool_size": 2},
                        {"type": "conv", "filters": 12, "kernel_size": 3, "padding": "same", "activation": "relu"},
                        {"type": "maxpool", "pool_size": 2},
                        {"type": "flatten"}]},
        "primary": {"metric": "val_loss", "label": "Validation loss after ≤ 3 epochs", "op": "<=",
                    "tiers": [0.9, 0.5, 0.3], "fmt": "float"},
        "gates": [],
        "xp": 200, "unlocks": ["weight_decay"],
        "hint": "Plain GD barely moves in 3 epochs. Try Adam or RMSprop with lr ≈ 0.003, or Momentum with a bigger lr.",
        "starter": None,
    },
    {
        "id": 5, "key": "overfit", "name": "Overfit Arena", "icon": "🪞", "color": "#f472b6",
        "story": ("A cruel Guild gives you only 90 training images. A big network will memorise them "
                  "perfectly and fail on anything new. Build a model that GENERALISES: small gap between "
                  "what it learned and what it can do."),
        "codex": ["overfitting", "generalization_gap", "weight_decay"],
        "dataset": {"dataset": "shapes", "n_train": 90, "shift": 3, "noise": 0.25},
        "toolbox": {"blocks": ALL_BLOCKS, "optimizers": ALL_OPTIMIZERS, "max_epochs": 30,
                    "weight_decay": True, "init": False},
        "primary": {"metric": "test_acc", "label": "Test accuracy", "op": ">=", "tiers": [0.60, 0.70, 0.78], "fmt": "pct"},
        "gates": [{"metric": "gap", "op": "<=", "value": 0.18, "label": "Train−validation gap ≤ 18 pts"}],
        "xp": 250, "unlocks": ["init"],
        "hint": "Flatten+Dense layers memorise. Try Conv→MaxPool→Conv→MaxPool→Global Average Pooling, Adam lr 0.01, ~30 epochs.",
        "starter": [{"type": "conv", "filters": 6, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2}, {"type": "gap"}],
    },
    {
        "id": 6, "key": "colour", "name": "Realm of Colour", "icon": "🌈", "color": "#a78bfa",
        "story": ("The shapes now glow in random colours: three input channels instead of one. "
                  "Nothing in your architecture is hard-coded — the first convolution simply grows "
                  "filters with 3 channels. Prove it."),
        "codex": ["channels", "init"],
        "dataset": {"dataset": "shapes_rgb", "n_train": 800, "shift": 3, "noise": 0.2},
        "toolbox": {"blocks": ALL_BLOCKS, "optimizers": ALL_OPTIMIZERS, "max_epochs": 8,
                    "weight_decay": True, "init": True},
        "primary": {"metric": "test_acc", "label": "Test accuracy", "op": ">=", "tiers": [0.8, 0.9, 0.95], "fmt": "pct"},
        "gates": [{"metric": "uses_conv", "op": ">=", "value": 1, "label": "Use at least one Conv layer"}],
        "xp": 250, "unlocks": ["boss"],
        "hint": "Same recipe as before, just more filters. The input shape (3,16,16) is detected automatically.",
        "starter": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
    },
    {
        "id": 7, "key": "citadel", "name": "Digit Citadel (Boss)", "icon": "🏰", "color": "#ef4444",
        "story": ("The final gate: real handwritten digits from the MNIST archive. 28×28 pixels, 10 classes, "
                  "and the Guild's strictest rule — fewer than 20,000 parameters and only 6 epochs. "
                  "Show that you are a true architect."),
        "codex": ["mnist", "capacity"],
        "dataset": {"dataset": "mnist", "n_train": 2000},
        "toolbox": {"blocks": ALL_BLOCKS, "optimizers": ALL_OPTIMIZERS, "max_epochs": 6,
                    "weight_decay": True, "init": True},
        "primary": {"metric": "test_acc", "label": "Test accuracy", "op": ">=", "tiers": [0.88, 0.93, 0.96], "fmt": "pct"},
        "gates": [{"metric": "n_params", "op": "<=", "value": 20000, "label": "At most 20,000 parameters"}],
        "xp": 400, "unlocks": [],
        "hint": "Two Conv+MaxPool stages then Flatten, trained with Adam (lr 0.003), already scores ~95%.",
        "starter": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2},
                    {"type": "conv", "filters": 16, "kernel_size": 3, "padding": "same", "activation": "relu"},
                    {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
    },
]

LEVEL_BY_ID = {l["id"]: l for l in LEVELS}


def rank_for(xp: int) -> Dict[str, Any]:
    idx = max(i for i, (t, _) in enumerate(RANKS) if xp >= t)
    nxt = RANKS[idx + 1][0] if idx + 1 < len(RANKS) else None
    return {"title": RANKS[idx][1], "index": idx, "floor": RANKS[idx][0], "next_at": nxt}


# ------------------------------------------------------------ evaluation
def metric_value(summary: Dict[str, Any], name: str) -> float:
    f = summary["final"]
    table = {
        "test_acc": f["test_acc"], "val_acc": f["val_acc"], "val_loss": f["val_loss"],
        "gap": f["gap"], "n_params": summary["n_params"], "train_time": summary["train_time"],
        "epochs_run": summary["epochs_run"],
        "uses_conv": float(summary["uses"]["conv"]), "uses_pooling": float(summary["uses"]["pooling"]),
        "uses_gap": float(summary["uses"]["gap"]),
    }
    return float(table[name])


def _cmp(value: float, op: str, target: float) -> bool:
    return value >= target if op == ">=" else value <= target


def evaluate_level(level: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    gates = []
    for g in level["gates"]:
        v = metric_value(summary, g["metric"])
        gates.append({"label": g["label"], "value": v, "target": g["value"], "ok": _cmp(v, g["op"], g["value"])})
    p = level["primary"]
    value = metric_value(summary, p["metric"])
    tiers_hit = [_cmp(value, p["op"], t) for t in p["tiers"]]
    gates_ok = all(g["ok"] for g in gates)
    # tiers are ordered easy -> hard, so count consecutive wins
    stars = 0
    if gates_ok:
        for hit in tiers_hit:
            if hit:
                stars += 1
            else:
                break
    return {
        "level_id": level["id"], "passed": stars >= 1, "stars": stars, "value": value,
        "primary": {**p, "value": value, "tiers_hit": tiers_hit}, "gates": gates, "gates_ok": gates_ok,
    }


def check_constraints(level: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """Return human-readable violations of the quest's toolbox rules."""
    tb = level["toolbox"]
    errors: List[str] = []
    if tb.get("fixed_blocks") is None:
        bad = sorted({b.get("type") for b in cfg["blocks"]} - set(tb["blocks"]))
        if bad:
            errors.append(f"Block(s) not allowed in this quest: {', '.join(bad)}.")
    elif cfg["blocks"] != tb["fixed_blocks"]:
        errors.append("The architecture is fixed in this quest.")
    if cfg["optimizer"] not in tb["optimizers"]:
        errors.append(f"Optimizer '{cfg['optimizer']}' is not available in this quest.")
    if cfg["epochs"] > tb["max_epochs"]:
        errors.append(f"This quest allows at most {tb['max_epochs']} epochs.")
    if cfg["weight_decay"] and not tb["weight_decay"]:
        errors.append("Weight decay is not unlocked in this quest.")
    return errors


def quest_config(level: Dict[str, Any], user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay the quest's forced dataset on the user's configuration."""
    cfg = {**user_cfg, **level["dataset"]}
    if not level["toolbox"].get("init", True):
        cfg["init"] = "he"
    if level["toolbox"].get("fixed_blocks") is not None:
        cfg["blocks"] = level["toolbox"]["fixed_blocks"]
    return cfg
