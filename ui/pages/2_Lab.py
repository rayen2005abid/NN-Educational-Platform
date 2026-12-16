"""Free Lab: any dataset, any architecture, any optimizer (nothing locked)."""
import numpy as np
import streamlit as st

from lib import api, battle, builder, configform, state, theme

pilot = state.page_setup("Free Lab", "🧪")
KEY = "lab"
TEMPLATES = {
    "Dense baseline": [{"type": "flatten"}, {"type": "dense", "units": 64, "activation": "relu"}],
    "Tiny CNN": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                 {"type": "maxpool", "pool_size": 2}, {"type": "flatten"}],
    "LeNet-style": [{"type": "conv", "filters": 6, "kernel_size": 5, "padding": "same", "activation": "tanh"},
                    {"type": "avgpool", "pool_size": 2},
                    {"type": "conv", "filters": 16, "kernel_size": 5, "padding": 0, "activation": "tanh"},
                    {"type": "avgpool", "pool_size": 2}, {"type": "flatten"},
                    {"type": "dense", "units": 64, "activation": "tanh"}],
    "Deep + GAP": [{"type": "conv", "filters": 8, "kernel_size": 3, "padding": "same", "activation": "relu"},
                   {"type": "maxpool", "pool_size": 2},
                   {"type": "conv", "filters": 16, "kernel_size": 3, "padding": "same", "activation": "relu"},
                   {"type": "maxpool", "pool_size": 2}, {"type": "gap"}],
}
try:
    cat = api.catalog()
    view = state.view()
    theme.hero("🧪 Free Lab", "Design, train and compare any CNN. Every block, optimizer and dataset is open.")
    theme.xp_header(view)

    st.markdown("#### 1 · Dataset")
    c1, c2, c3, c4 = st.columns(4)
    name = c1.selectbox("Dataset", list(cat["datasets"]), format_func=lambda d: cat["datasets"][d]["title"])
    n_train = c2.slider("Training images", 100, 3000 if name == "mnist" else 2000, 800 if name != "mnist" else 1500, 50)
    shift = c3.slider("Max shift (px)", 0, 6, 3, disabled=name == "mnist")
    noise = c4.slider("Pixel noise", 0.0, 0.5, 0.15, 0.05, disabled=name == "mnist")
    ds_opts = {"dataset": name, "n_train": n_train, **({} if name == "mnist" else {"shift": shift, "noise": noise})}
    with st.expander("Preview samples & inferred dimensions", expanded=False):
        try:
            d = api.dataset_samples(name, 2, **{k: v for k, v in ds_opts.items() if k != "dataset"})
            i = d["info"]
            st.markdown(theme.pill(f"{i['channels']}×{i['height']}×{i['width']} (C×H×W)") +
                        theme.pill(f"{i['num_classes']} classes") +
                        theme.pill(f"{i['n_train']}/{i['n_val']}/{i['n_test']} train/val/test"), unsafe_allow_html=True)
            cols = st.columns(min(len(d["samples"]), 10))
            for col, s in zip(cols, d["samples"]):
                img = np.array(s["image"])
                col.image(np.moveaxis(img, 0, -1) if img.shape[0] == 3 else img[0], caption=s["class_name"],
                          use_container_width=True, clamp=True)
        except api.ApiError as e:
            state.fail(e)

    st.markdown("#### 2 · Architecture")
    builder.init(KEY, TEMPLATES["Tiny CNN"], cat)
    tcols = st.columns(len(TEMPLATES) + 1)
    for col, (tname, tb) in zip(tcols, TEMPLATES.items()):
        if col.button(tname, key=f"tpl_{tname}", use_container_width=True):
            builder.init(KEY, tb, cat, force=True)
            st.rerun()
    if tcols[-1].button("🗑 Clear", key="tpl_clear", use_container_width=True):
        builder.init(KEY, [], cat, force=True)
        st.rerun()
    report = builder.analyze({**ds_opts, "blocks": builder.clean(KEY)})
    builder.editor(KEY, cat, list(cat["blocks"]), report)
    blocks = builder.clean(KEY)
    report = builder.analyze({**ds_opts, "blocks": blocks})
    builder.checker(report)

    st.markdown("#### 3 · Training")
    train_cfg = configform.training_form(KEY, cat)
    cfg = {**ds_opts, "blocks": blocks, **train_cfg}
    label = st.text_input("Run label (shown in comparisons)", value="", placeholder="e.g. tiny CNN + adam")

    a, b = st.columns([1, 1])
    run_ok = bool(report and report["ok"]) and bool(blocks)
    if b.button("🛡️ Verify my backprop (gradient check)", disabled=not run_ok, use_container_width=True,
                help="Compares the hand-written backward pass with numerical derivatives on YOUR network."):
        try:
            g = api.gradcheck(pilot, cfg)
            st.markdown(f'<div class="{"card" if g["ok"] else "err"}">{"✅ All gradients match finite differences" if g["ok"] else "❌ Mismatch found"}</div>',
                        unsafe_allow_html=True)
            st.dataframe(g["rows"], hide_index=True, use_container_width=True)
            theme.celebrate_achievements(g["new_achievements"])
        except api.ApiError as e:
            state.fail(e)
    if a.button("🚀 Train", type="primary", disabled=not run_ok, use_container_width=True):
        try:
            job = api.start_training(pilot, cfg, label=label)
            snap = battle.watch(job["job_id"], "Training")
            st.session_state["current_job"] = job["job_id"]
            st.session_state["lab_result"] = snap
            state.view()
        except api.ApiError as e:
            state.fail(e)
    if st.session_state.get("lab_result"):
        st.divider()
        battle.outcome(st.session_state["lab_result"], show_quest=False)
        st.page_link("pages/3_Results.py", label="Open results, confusion matrix & prediction", icon="📊")
        st.page_link("pages/4_Inspector.py", label="Inspect filters and feature maps", icon="🔬")
        st.page_link("pages/5_Experiments.py", label="Run a controlled experiment from this setup", icon="⚖️")
        st.session_state["lab_cfg"] = st.session_state["lab_result"]["config"]
except api.ApiError as e:
    state.fail(e)
