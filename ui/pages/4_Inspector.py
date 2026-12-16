"""Inspector: learned filters, feature maps, activations and tensor flow of a trained network."""
import numpy as np
import streamlit as st

from lib import api, charts, runpick, state, theme

pilot = state.page_setup("Inspector", "🔬")


def up(a: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upscale so tiny kernels are visible."""
    return np.kron(a, np.ones((factor, factor)))


def norm(a: np.ndarray) -> np.ndarray:
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(a)


try:
    theme.hero("🔬 Inspector", "See what the network learned: kernels, feature maps, activations and every tensor shape.")
    snap = runpick.pick(pilot, "insp_run")
    jid, s = snap["job_id"], snap["summary"]
    t1, t2, t3 = st.tabs(["🧿 Learned filters", "🗺️ Feature & activation maps", "🧮 Tensor flow"])

    with t1:
        fl = api.filters(jid)["layers"]
        if not fl:
            st.info("This architecture has no convolution layers, so there are no filters to show.")
        for L in fl:
            st.markdown(f"**{L['label']}** — {L['n_filters']} filters, each {L['in_channels']}×{L['kernel']}×{L['kernel']} "
                        f"(showing up to 32). Brighter = larger weight.")
            cols = st.columns(8)
            for k, filt in enumerate(L["filters"]):
                a = np.array(filt)                         # (C, k, k)
                if a.shape[0] == 3:
                    img = up(np.moveaxis(a, 0, -1).reshape(a.shape[1], a.shape[2], 3), 1)
                    img = np.kron(img, np.ones((12, 12, 1)))
                else:
                    img = up(a.mean(axis=0), 12)
                cols[k % 8].image(img, caption=f"#{k + 1}", use_container_width=True, clamp=True)
        st.caption("Early filters usually become edge/blob detectors; later ones combine them into shapes.")

    with t2:
        c1, c2, c3 = st.columns([1, 1, 2])
        split = c1.selectbox("Split", ["test", "val", "train"])
        idx = c2.number_input("Image index", 0, 10_000, 0)
        n_ch = c3.slider("Max channels per layer", 4, 32, 12)
        r = api.activations(jid, split=split, index=int(idx), max_channels=int(n_ch))
        st.markdown(f"**Prediction:** {r['pred_name']} ({max(r['probs']):.0%}) · true class: {r['true_name']} "
                    f"{'✅' if r['true_label'] == r['pred'] else '❌'}")
        for L in r["layers"]:
            if L["type"] == "softmax":
                st.plotly_chart(charts.prob_bars(L["values"], r["class_names"], r["pred"], r["true_label"]),
                                use_container_width=True)
                continue
            st.markdown(f"**{L['label']}** · shape `{'×'.join(map(str, L['shape']))}` · "
                        f"min {L['stats']['min']:.2f} / mean {L['stats']['mean']:.2f} / max {L['stats']['max']:.2f}" +
                        (f" · {L['stats']['zero_frac']:.0%} zeros" if "zero_frac" in L["stats"] else ""))
            if L["kind"] == "maps":
                maps = [np.array(m) for m in L["maps"]]
                if L["type"] == "input" and len(r["image"]) == 3:      # colour input: show as RGB
                    st.image(np.moveaxis(np.array(r["image"]), 0, -1), width=140, clamp=True)
                    continue
                cols = st.columns(min(len(maps), 12))
                for k, m in enumerate(maps):
                    cols[k % len(cols)].image(up(norm(m), max(1, 64 // max(m.shape))), caption=f"ch {k}",
                                              use_container_width=True, clamp=True)
                if L["n_channels"] > len(maps):
                    st.caption(f"…{L['n_channels'] - len(maps)} more channels not shown")
            else:
                st.bar_chart(L["values"], height=110)

    with t3:
        rep = s["architecture"]
        st.markdown(theme.pill(f"{rep['total_params']:,} parameters", "gold") + theme.pill(f"{rep['total_macs']:,} MACs per image"),
                    unsafe_allow_html=True)
        st.dataframe([{
            "layer": r_["layer"], "input": "×".join(map(str, r_["input_shape"])),
            "output": "×".join(map(str, r_["output_shape"])), "params": r_["params"], "MACs": r_["macs"],
            "receptive field": r_["receptive_field"],
        } for r_ in rep["layers"]], hide_index=True, use_container_width=True)
        st.plotly_chart(charts.architecture_diagram(rep), use_container_width=True)
except api.ApiError as e:
    state.fail(e)
