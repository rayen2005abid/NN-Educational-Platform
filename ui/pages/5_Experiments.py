"""Experiments: change ONE factor, keep everything else identical, compare, export for the report."""
import csv
import io
import time

import streamlit as st

from lib import api, charts, state, theme

pilot = state.page_setup("Experiments", "⚖️")

PRESETS = {
    "Tiny CNN · shapes": {"dataset": "shapes", "n_train": 800, "blocks": [
        {"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
        {"type": "maxpool", "pool_size": 2},
        {"type": "conv", "filters": 16, "kernel_size": 3, "padding": "same", "activation": "relu"},
        {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
        "optimizer": "adam", "lr": 0.003, "epochs": 6, "batch_size": 32, "seed": 0},
    "Tiny CNN · MNIST": {"dataset": "mnist", "n_train": 1500, "blocks": [
        {"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
        {"type": "maxpool", "pool_size": 2},
        {"type": "conv", "filters": 16, "kernel_size": 3, "padding": "same", "activation": "relu"},
        {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
        "optimizer": "adam", "lr": 0.003, "epochs": 4, "batch_size": 32, "seed": 0},
}


def rows_of(exp):
    out = []
    for r in exp["runs"]:
        if r["final"]:
            f = r["final"]
            out.append({"label": str(r["value"]), "test_acc": f["test_acc"], "val_acc": f["val_acc"],
                        "gap": f["gap"], "val_loss": f["val_loss"], "convergence_epoch": f["convergence_epoch"],
                        "train_time": r["train_time"], "n_params": r["n_params"]})
    return out


def report_md(exp, rows):
    b = exp["base"]
    lines = [f"# Experiment: effect of **{exp['title']}**", "",
             f"Fixed: dataset `{b['dataset']}`, optimizer `{b['optimizer']}`, lr {b['lr']}, epochs {b['epochs']}, "
             f"batch {b['batch_size']}, seed {b['seed']}, init `{b['init']}` (only the factor above varies).", "",
             "| value | test acc | val acc | gap | val loss | converged at | time (s) | params |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['test_acc']:.3f} | {r['val_acc']:.3f} | {r['gap']:+.3f} | {r['val_loss']:.3f} | "
                     f"{r['convergence_epoch']} | {r['train_time']:.1f} | {r['n_params']:,} |")
    best = max(rows, key=lambda r: r["test_acc"])
    fast = min(rows, key=lambda r: r["convergence_epoch"])
    over = max(rows, key=lambda r: r["gap"])
    lines += ["", f"- Best test accuracy: **{best['label']}** ({best['test_acc']:.1%}).",
              f"- Fastest convergence: **{fast['label']}** (epoch {fast['convergence_epoch']}).",
              f"- Largest overfitting gap: **{over['label']}** ({over['gap'] * 100:+.1f} pts)."]
    return "\n".join(lines)


try:
    theme.hero("⚖️ Controlled experiments", "Vary exactly one factor; seed, data and initial weights stay identical.")
    cat = api.catalog()
    factors = api.experiment_factors()

    st.markdown("#### 1 · Base configuration")
    options = list(PRESETS)
    last = st.session_state.get("lab_cfg")
    if last:
        options = ["Last Free-Lab run"] + options
    choice = st.selectbox("Start from", options)
    base = last if choice == "Last Free-Lab run" else PRESETS[choice]
    base = {k: v for k, v in base.items() if k in ("dataset", "n_train", "shift", "noise", "blocks", "optimizer", "lr",
                                                    "epochs", "batch_size", "seed", "init", "weight_decay", "optimizer_params")}
    st.json(base, expanded=False)

    st.markdown("#### 2 · Factor to vary")
    fk = st.selectbox("Factor", list(factors), format_func=lambda k: factors[k]["title"])
    vals = factors[fk]["values"]
    chosen = st.multiselect("Values to compare (2–6)", vals, default=vals[:4] if len(vals) > 4 else vals)
    same_lr = False
    if fk == "optimizer":
        same_lr = st.checkbox("Keep the base learning rate for every optimizer", value=False,
                              help="Off: each optimizer uses its own recommended learning rate.")
    if factors[fk].get("note"):
        st.caption(factors[fk]["note"])

    if st.button("▶ Run experiment", type="primary", disabled=not (2 <= len(chosen) <= 6)):
        try:
            started = api.start_experiment(pilot, base, fk, chosen, same_lr)
            st.session_state["experiment_id"] = started["experiment_id"]
        except api.ApiError as e:
            state.fail(e)

    eid = st.session_state.get("experiment_id")
    if eid:
        st.divider()
        slot = st.empty()
        draws = 0
        while True:
            draws += 1
            exp = api.experiment(eid)
            with slot.container():
                st.markdown(f"#### Results — {exp['title']}")
                prog = [f"{r['label']}: {r['state']} ({r['epoch']}/{r['total_epochs']})" for r in exp["runs"]]
                st.caption(" · ".join(prog))
                hist = {r["label"]: r["history"] for r in exp["runs"] if r["history"]["epoch"]}
                if hist:
                    st.plotly_chart(charts.learning_curves(hist, show_train=False), use_container_width=True,
                                    key=f"exp_{eid}_{draws}")
            if exp["finished"]:
                break
            time.sleep(0.8)
        rows = rows_of(exp)
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
            c = st.columns(3)
            c[0].plotly_chart(charts.comparison_bars(rows, "test_acc", "Test accuracy"), use_container_width=True)
            c[1].plotly_chart(charts.comparison_bars(rows, "convergence_epoch", "Epochs to converge", ".0f"), use_container_width=True)
            c[2].plotly_chart(charts.comparison_bars(rows, "train_time", "Training time (s)", ".1f"), use_container_width=True)
            md = report_md(exp, rows)
            st.markdown("#### 📝 Auto-summary (paste into your report)")
            st.markdown(md)
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            d1, d2 = st.columns(2)
            d1.download_button("⬇ Download CSV", buf.getvalue(), f"experiment_{fk}.csv", "text/csv")
            d2.download_button("⬇ Download Markdown", md, f"experiment_{fk}.md", "text/markdown")
        failed = [r for r in exp["runs"] if r["state"] == "failed"]
        for r in failed:
            st.markdown(f'<div class="err">Run {r["label"]} failed: {theme.esc(r["error"])}</div>', unsafe_allow_html=True)
except api.ApiError as e:
    state.fail(e)
