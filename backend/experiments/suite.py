"""The graded experiment suite (objectives §5): one factor at a time, several seeds, exported for the report.

Run from ``backend/``:

    python -m experiments.suite                 # everything (about 10 minutes)
    python -m experiments.suite pooling optimizer --seeds 3
    python -m experiments.suite --quick         # 1 seed, for a smoke run

Outputs (``docs/experiments/``): ``results.json``, one ``<experiment>.csv`` each, PNG figures, ``RESULTS.md``.

Fairness rules (enforced by ``apply_factor``): inside one experiment the dataset (and its split), architecture,
epochs, batch size, initialiser and seed list are identical; only the studied factor changes.  Runs are executed
sequentially so training times are comparable.
"""
import argparse
import copy
import csv
import json
import statistics as stats
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from jobs import runner
from .factors import apply_factor

OUT = Path(__file__).resolve().parents[2] / "docs" / "experiments"

CONV = lambda f=8, k=3: {"type": "conv", "filters": f, "kernel_size": k, "padding": "same", "activation": "relu"}
POOL = {"type": "maxpool", "pool_size": 2}
BASE = {
    "dataset": "shapes", "n_train": 800, "shift": 3, "noise": 0.2, "data_seed": 0,
    "blocks": [CONV(8), POOL, CONV(16), POOL, {"type": "flatten"}],
    "optimizer": "adam", "lr": 0.003, "epochs": 8, "batch_size": 32, "init": "he", "weight_decay": 0.0,
}
MNIST_BASE = {**BASE, "dataset": "mnist", "n_train": 1500, "epochs": 4}

# name -> (title, hypothesis, base, factor, values, extra options)
EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "A1_depth": dict(
        title="Architecture: number of conv+pool blocks", factor="depth", values=[1, 2, 3], base=BASE,
        hypothesis="More conv blocks enlarge the receptive field and extract hierarchical features, improving accuracy "
                   "until the 16x16 images are exhausted (diminishing or negative returns at depth 3)."),
    "A2_filters": dict(
        title="Architecture: filters per convolution", factor="filters", values=[2, 4, 8, 16], base=BASE,
        hypothesis="More filters raise capacity and accuracy but also parameters and time; few filters underfit."),
    "A3_kernel": dict(
        title="Architecture: kernel size", factor="kernel_size", values=[1, 3, 5], base=BASE,
        hypothesis="A 1x1 kernel sees no spatial context and should fail on shapes; 3x3 is enough; 5x5 adds parameters "
                   "with little gain."),
    "A4_head": dict(
        title="Architecture: Flatten vs Global Average Pooling", factor="head", values=["flatten", "gap"], base=BASE,
        hypothesis="GAP removes most dense parameters (less overfitting) but discards spatial layout, "
                   "which may cost accuracy on small images."),
    "B1_pooling": dict(
        title="Pooling type", factor="pooling", values=["maxpool", "avgpool", "minpool", "none"], base=BASE,
        hypothesis="Max pooling keeps the strongest edge responses and should win; average pooling blurs; min pooling "
                   "keeps the weakest response; no pooling keeps more parameters and tends to overfit."),
    "B2_pooling_mnist": dict(
        title="Pooling type on MNIST", factor="pooling", values=["maxpool", "avgpool", "minpool", "none"],
        base=MNIST_BASE, seeds=2,
        hypothesis="The ranking found on shapes should transfer to real digits."),
    "C1_optimizer": dict(
        title="Optimizer (each with its recommended learning rate)", factor="optimizer",
        values=["gd", "momentum", "rmsprop", "adam"], base=BASE,
        hypothesis="Adam and RMSprop converge fastest; plain GD is slowest with the same epoch budget; Momentum sits between."),
    "C2_optimizer_same_lr": dict(
        title="Optimizer with the SAME learning rate (0.01)", factor="optimizer",
        values=["gd", "momentum", "rmsprop", "adam"], base={**BASE, "lr": 0.01}, same_lr=True,
        hypothesis="With an identical learning rate the optimizers differ in stability: adaptive methods are more "
                   "sensitive to a too-large step, GD to a too-small one."),
    "C3_optimizer_mnist": dict(
        title="Optimizer on MNIST", factor="optimizer", values=["gd", "momentum", "rmsprop", "adam"],
        base=MNIST_BASE, seeds=2,
        hypothesis="The convergence-speed ranking should also hold on MNIST."),
    "D1_lr": dict(
        title="Learning rate (Adam)", factor="lr", values=[0.0003, 0.001, 0.003, 0.01, 0.03], base=BASE,
        hypothesis="Too small a learning rate converges slowly; too large oscillates or diverges; an optimum lies around 3e-3."),
    "D2_batch": dict(
        title="Batch size (Adam)", factor="batch_size", values=[8, 16, 32, 64, 128], base=BASE,
        hypothesis="Small batches give more updates per epoch (faster per-epoch progress, noisier, slower wall-clock); "
                   "very large batches need more epochs."),
    "D3_epochs": dict(
        title="Number of epochs (overfitting onset, 90 training images)", factor="epochs", values=[2, 5, 10, 20, 40],
        base={**BASE, "n_train": 90, "noise": 0.25, "blocks": [CONV(8), POOL, CONV(16), POOL, {"type": "flatten"}]},
        hypothesis="With very little data, validation accuracy plateaus then the train/validation gap widens as epochs grow."),
    "D4_weight_decay": dict(
        title="Weight decay (90 training images)", factor="weight_decay", values=[0.0, 0.001, 0.01, 0.05],
        base={**BASE, "n_train": 90, "noise": 0.25, "epochs": 30},
        hypothesis="Moderate L2 shrinks the train/validation gap; too much underfits."),
    "D5_init": dict(
        title="Weight initialisation", factor="init", values=["he", "xavier", "small"], base=BASE,
        hypothesis="He suits ReLU; Xavier is close; a tiny N(0, 0.01) init learns slowly early on."),
}

METRICS = ["test_acc", "val_acc", "val_loss", "gap", "convergence_epoch"]


def run_one(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = runner.validate(cfg)
    _, _, s = runner.execute(cfg)
    f = s["final"]
    return {"test_acc": f["test_acc"], "val_acc": f["val_acc"], "val_loss": f["val_loss"], "gap": f["gap"],
            "train_acc": f["train_acc"], "convergence_epoch": f["convergence_epoch"],
            "train_time": s["train_time"], "n_params": s["n_params"], "history": s["history"]}


def mean_std(xs: List[float]):
    return (stats.mean(xs), stats.stdev(xs) if len(xs) > 1 else 0.0)


def run_experiment(key: str, spec: Dict[str, Any], seeds: int) -> Dict[str, Any]:
    seeds = min(seeds, spec.get("seeds", seeds))
    rows = []
    for v in spec["values"]:
        runs = []
        for seed in range(seeds):
            base = {**copy.deepcopy(spec["base"]), "seed": seed}
            cfg = apply_factor(base, spec["factor"], v, spec.get("same_lr", False))
            try:
                runs.append(run_one(cfg))
            except FloatingPointError as e:        # diverged: record as failure, keep going
                runs.append({"test_acc": 0.0, "val_acc": 0.0, "val_loss": float("nan"), "gap": 0.0, "train_acc": 0.0,
                             "convergence_epoch": 0, "train_time": 0.0, "n_params": 0, "history": {}, "diverged": True})
            print(f"   {key} {spec['factor']}={v} seed={seed}: test {runs[-1]['test_acc']:.3f} "
                  f"({runs[-1]['train_time']:.1f}s)", flush=True)
        row: Dict[str, Any] = {"value": v, "n_params": runs[0]["n_params"], "seeds": seeds,
                               "diverged": sum(1 for r in runs if r.get("diverged"))}
        for m in METRICS + ["train_time", "train_acc"]:
            vals = [r[m] for r in runs if r.get(m) == r.get(m)]
            row[m], row[m + "_std"] = mean_std(vals) if vals else (float("nan"), 0.0)
        # mean validation curve (for the figures)
        hs = [r["history"] for r in runs if r["history"].get("epoch")]
        if hs:
            n = min(len(h["epoch"]) for h in hs)
            row["curve"] = {k: [stats.mean(h[k][i] for h in hs) for i in range(n)]
                            for k in ("val_acc", "train_acc", "val_loss", "train_loss")}
            row["curve"]["epoch"] = hs[0]["epoch"][:n]
        rows.append(row)
    return {"key": key, "title": spec["title"], "factor": spec["factor"], "hypothesis": spec["hypothesis"],
            "base": {k: spec["base"][k] for k in ("dataset", "n_train", "optimizer", "lr", "epochs", "batch_size", "init")},
            "seeds": seeds, "rows": rows}


def write_outputs(results: List[Dict[str, Any]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old = OUT / "results.json"
    if old.exists():                                   # merge: a partial rerun replaces only its own experiments
        prev = {r["key"]: r for r in json.loads(old.read_text(encoding="utf-8"))}
        prev.update({r["key"]: r for r in results})
        results = [prev[k] for k in EXPERIMENTS if k in prev]
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for r in results:
        with open(OUT / f"{r['key']}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["value", "params", "seeds", "test_acc", "test_acc_std", "val_acc", "gap", "val_loss",
                        "convergence_epoch", "train_time_s"])
            for x in r["rows"]:
                w.writerow([x["value"], x["n_params"], x["seeds"], f"{x['test_acc']:.4f}".replace(".", ","),
                            f"{x['test_acc_std']:.4f}".replace(".", ","), f"{x['val_acc']:.4f}".replace(".", ","),
                            f"{x['gap']:.4f}".replace(".", ","), f"{x['val_loss']:.4f}".replace(".", ","),
                            f"{x['convergence_epoch']:.1f}".replace(".", ","), f"{x['train_time']:.2f}".replace(".", ",")])
    try:
        make_figures(results)
    except Exception as e:                                   # figures are optional
        print("figures skipped:", e)
    (OUT / "RESULTS.md").write_text(render_markdown(results), encoding="utf-8")


def make_figures(results: List[Dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})
    for r in results:
        labels = [str(x["value"]) for x in r["rows"]]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ax[0].bar(labels, [x["test_acc"] for x in r["rows"]], yerr=[x["test_acc_std"] for x in r["rows"]],
                  color="#0891b2", capsize=4)
        ax[0].set_ylim(0, 1.05); ax[0].set_title("Test accuracy (mean ± std)")
        for i, x in enumerate(r["rows"]):
            ax[0].text(i, min(x["test_acc"] + 0.02, 1.0), f"{x['test_acc']:.2f}", ha="center", fontsize=8)
        for x in r["rows"]:
            if "curve" in x:
                ax[1].plot(x["curve"]["epoch"], x["curve"]["val_acc"], marker="o", ms=3, label=str(x["value"]))
                ax[2].plot(x["curve"]["epoch"], x["curve"]["val_loss"], marker="o", ms=3, label=str(x["value"]))
        ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7)
        ax[2].set_title("Validation loss"); ax[2].set_xlabel("epoch")
        fig.suptitle(r["title"], fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"{r['key']}.png")
        plt.close(fig)


def render_markdown(results: List[Dict[str, Any]]) -> str:
    out = ["# Experimental results", "",
           "Generated by `python -m experiments.suite`. Each cell is the **mean over seeds** (± std for test accuracy). "
           "Within an experiment only the studied factor changes (dataset split, architecture, epochs, batch size, "
           "initialiser and the seed list are identical). Times are sequential wall-clock seconds on one CPU.", ""]
    for r in results:
        b = r["base"]
        out += [f"## {r['key']} — {r['title']}", "",
                f"*Hypothesis:* {r['hypothesis']}", "",
                f"*Fixed:* dataset `{b['dataset']}` ({b['n_train']} train images), optimizer `{b['optimizer']}`, lr {b['lr']}, "
                f"{b['epochs']} epochs, batch {b['batch_size']}, init `{b['init']}`, {r['seeds']} seed(s).", "",
                f"| {r['factor']} | params | test acc | val acc | gap (pts) | val loss | converged at (epoch) | time (s) |",
                "|---|---|---|---|---|---|---|---|"]
        for x in r["rows"]:
            flag = f" ⚠ {x['diverged']} diverged" if x["diverged"] else ""
            out.append(f"| {x['value']}{flag} | {x['n_params']:,} | {x['test_acc']:.3f} ± {x['test_acc_std']:.3f} | "
                       f"{x['val_acc']:.3f} | {x['gap'] * 100:+.1f} | {x['val_loss']:.3f} | {x['convergence_epoch']:.1f} | "
                       f"{x['train_time']:.1f} |")
        best = max(r["rows"], key=lambda x: x["test_acc"])
        fast = min(r["rows"], key=lambda x: x["convergence_epoch"])
        out += ["", f"Best test accuracy: **{best['value']}** ({best['test_acc']:.3f}); fastest convergence: "
                    f"**{fast['value']}** (epoch {fast['convergence_epoch']:.1f}).", "",
                f"![{r['key']}]({r['key']}.png)", ""]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiment keys or prefixes (default: all)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    seeds = 1 if args.quick else args.seeds
    keys = [k for k in EXPERIMENTS if not args.names or any(k.startswith(n) or n in k for n in args.names)]
    results, t0 = [], time.time()
    for k in keys:
        print(f"== {k}: {EXPERIMENTS[k]['title']}", flush=True)
        results.append(run_experiment(k, EXPERIMENTS[k], seeds))
    write_outputs(results)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
