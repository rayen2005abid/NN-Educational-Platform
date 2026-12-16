"""Codex: lessons + an interactive convolution / pooling playground running the real engine."""
import numpy as np
import streamlit as st

from lib import api, charts, content, state, theme

pilot = state.page_setup("Codex", "📜", require_pilot=False)
try:
    theme.hero("📜 The Codex", "Every component of the network: the idea, the maths, and a playground.")
    t1, t2 = st.tabs(["📖 Lessons", "🧪 Convolution & pooling lab"])

    with t1:
        cols = st.columns(2)
        for i, cid in enumerate(content.CODEX_ORDER):
            c = content.CODEX[cid]
            with cols[i % 2].expander(f"{c['icon']}  {c['title']}"):
                st.write(c["text"])
                for tex in c["latex"]:
                    st.latex(tex)

        st.markdown("---")
        word = st.text_input("🗝️ Whisper a word to the Codex…", key="whisper", placeholder="…if you dare",
                             label_visibility="collapsed").strip().lower()
        if word:
            if word in content.SECRETS:
                title, body = content.SECRETS[word]
                st.markdown(f'<div class="card pop glow" style="--accent:#a78bfa"><b>{theme.esc(title)}</b>'
                            f'<div class="muted">{theme.esc(body)}</div></div>', unsafe_allow_html=True)
                if pilot and not st.session_state.get("_whispered"):
                    st.session_state["_whispered"] = True
                    try:
                        r = api.secret(pilot, "whisper")
                        theme.celebrate_achievements(r["new_achievements"])
                    except api.ApiError:
                        pass
            else:
                st.caption("The Codex stays silent. Try a word from the lessons… or a name you admire.")

    with t2:
        st.markdown("Pick an image and a kernel. The numbers below are computed by **the platform's own Conv2D / Pool "
                    "layers**, not by a library.")
        d = api.dataset_samples("shapes", 1)
        names = [s["class_name"] for s in d["samples"]]
        pick = st.selectbox("Sample image", names)
        img = np.array(next(s["image"] for s in d["samples"] if s["class_name"] == pick))[0]
        c1, c2, c3 = st.columns(3)
        preset = c1.selectbox("Kernel preset", list(content.KERNELS))
        stride = c2.number_input("Stride", 1, 4, 1)
        pad = c3.number_input("Padding", 0, 3, 0)
        k = np.array(content.KERNELS[preset], dtype=float)
        st.markdown("**Kernel** (editable)")
        ker = np.array(st.data_editor(k.tolist(), hide_index=True, use_container_width=False, key=f"k_{preset}"), dtype=float)
        out = api.demo_convolve(image=img.tolist(), kernel=ker.tolist(), stride=int(stride), padding=int(pad))
        oh, ow = out["out_shape"]
        cy = st.slider("Output row", 0, oh - 1, min(2, oh - 1))
        cx = st.slider("Output column", 0, ow - 1, min(2, ow - 1))
        out = api.demo_convolve(image=img.tolist(), kernel=ker.tolist(), stride=int(stride), padding=int(pad), cell=[cy, cx])
        a, b, c = st.columns(3)
        a.plotly_chart(charts.image_fig(img, "Input", 240), use_container_width=True)
        b.plotly_chart(charts.image_fig(np.array(out["output"]), f"Output {oh}×{ow}", 240, "Viridis"), use_container_width=True)
        c.markdown(f"**Output pixel ({cy},{cx})** = Σ window ⊙ kernel")
        c.dataframe(np.round(np.array(out["window"]), 2), hide_index=True)
        c.dataframe(np.round(np.array(out["products"]), 2), hide_index=True)
        c.markdown(f"Sum = **{out['value']:.3f}**")
        st.latex(r"H_{out}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1")
        st.divider()
        st.markdown("**Pooling** of the same image")
        pc = st.columns(4)
        size = pc[0].number_input("Window", 2, 4, 2)
        pc[1].plotly_chart(charts.image_fig(img, "Input", 200), use_container_width=True)
        for col, mode in zip(pc[1:], ["max", "avg", "min"]):
            r = api.demo_pool(image=img.tolist(), mode=mode, pool_size=int(size))
            col.plotly_chart(charts.image_fig(np.array(r["output"]), f"{mode.capitalize()}Pool", 200, "Viridis"),
                             use_container_width=True)
except api.ApiError as e:
    state.fail(e)
