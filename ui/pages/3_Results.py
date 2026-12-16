"""Results: learning curves, confusion matrix, per-class accuracy, mistakes, and prediction on a new image."""
import io

import numpy as np
import streamlit as st

from lib import api, charts, runpick, state, theme

pilot = state.page_setup("Results", "📊")
try:
    theme.hero("📊 Results & Prediction", "Evaluate a trained network on held-out data, then try it on your own image.")
    snap = runpick.pick(pilot, "res_run")
    s = snap["summary"]
    f, cfg = s["final"], s["config"]
    jid = snap["job_id"]

    cols = st.columns(6)
    cols[0].metric("Test accuracy", f"{f['test_acc']:.1%}")
    cols[1].metric("Test loss", f"{f['test_loss']:.3f}")
    cols[2].metric("Gap (train−val)", f"{f['gap'] * 100:+.1f} pts")
    cols[3].metric("Converged at", f"epoch {f['convergence_epoch']}")
    cols[4].metric("Parameters", f"{s['n_params']:,}")
    cols[5].metric("Time", f"{s['train_time']:.1f}s")
    ds = s["dataset"]
    st.markdown(theme.pill(f"{cfg['optimizer']} lr={cfg['lr']:g}") + theme.pill(f"batch {cfg['batch_size']}") +
                theme.pill(f"{s['epochs_run']} epochs") + theme.pill(f"init {cfg['init']}") +
                theme.pill(f"input {ds['channels']}×{ds['height']}×{ds['width']}") +
                theme.pill(f"{ds['num_classes']} classes"), unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["📈 Learning curves & confusion matrix", "🔮 Predict an image", "❌ Mistakes"])
    with t1:
        a, b = st.columns([3, 2])
        a.plotly_chart(charts.learning_curves({"run": s["history"]}), use_container_width=True)
        b.markdown("**Confusion matrix** (test set; rows = true class, colour = row-normalised)")
        b.plotly_chart(charts.confusion_heatmap(s["confusion_matrix"], s["class_names"]), use_container_width=True)
        acc = s["per_class_acc"]
        st.markdown("**Accuracy per class**")
        st.bar_chart({n: a_ for n, a_ in zip(s["class_names"], acc)}, height=200)
        gap = f["gap"]
        if gap > 0.15:
            st.markdown('<div class="warn">⚠ Large train/validation gap: the network is <b>overfitting</b>. '
                        'Try fewer parameters, weight decay, or more data.</div>', unsafe_allow_html=True)
        elif f["val_acc"] < 0.6:
            st.markdown('<div class="warn">⚠ Low accuracy: the network is <b>underfitting</b>. Add capacity (filters, '
                        'conv layers), train longer or adjust the learning rate.</div>', unsafe_allow_html=True)

    with t2:
        c, h, w = ds["channels"], ds["height"], ds["width"]
        mode = st.radio("Image source", ["Test set", "Upload a file", "Draw"], horizontal=True)
        result = None
        if mode == "Test set":
            i = st.slider("Test image #", 0, ds["n_test"] - 1, 0)
            result = api.activations(jid, split="test", index=i, max_channels=1)
        elif mode == "Upload a file":
            up = st.file_uploader("PNG / JPG (any size; it is resized to the network input)", type=["png", "jpg", "jpeg"])
            inv = st.checkbox("Invert colours (white digit on black background)", value=True)
            if up:
                from PIL import Image
                im = Image.open(io.BytesIO(up.read())).convert("RGB" if c == 3 else "L").resize((w, h))
                arr = np.asarray(im, dtype=np.float32) / 255.0
                arr = (1 - arr) if inv else arr
                arr = np.moveaxis(arr, -1, 0) if c == 3 else arr[None]
                result = api.activations(jid, image=arr.tolist(), max_channels=1)
        else:
            try:
                from streamlit_drawable_canvas import st_canvas
                cv = st_canvas(fill_color="#fff", stroke_width=14, stroke_color="#fff", background_color="#000",
                               height=224, width=224, drawing_mode="freedraw", key="canvas")
                if cv.image_data is not None and cv.image_data[..., :3].max() > 0:
                    from PIL import Image
                    im = Image.fromarray(cv.image_data.astype("uint8")).convert("RGB" if c == 3 else "L").resize((w, h))
                    arr = np.asarray(im, dtype=np.float32) / 255.0
                    arr = np.moveaxis(arr, -1, 0) if c == 3 else arr[None]
                    result = api.activations(jid, image=arr.tolist(), max_channels=1)
            except ImportError:
                st.info("Drawing needs the optional package: `pip install streamlit-drawable-canvas`. "
                        "Use 'Upload a file' or 'Test set' meanwhile.")
        if result:
            a, b = st.columns([1, 2])
            a.plotly_chart(charts.image_fig(result["image"], "Network input", h=240), use_container_width=True)
            good = result["true_label"] is None or result["true_label"] == result["pred"]
            a.markdown(f"**Prediction: {result['pred_name']}** ({max(result['probs']):.0%})" +
                       ("" if result["true_name"] is None else
                        f"  \nTrue class: **{result['true_name']}** {'✅' if good else '❌'}"))
            b.plotly_chart(charts.prob_bars(result["probs"], result["class_names"], result["pred"], result["true_label"]),
                           use_container_width=True)

    with t3:
        er = api.errors(jid, 12)
        st.markdown(f"**{er['n_wrong']}** misclassified test images" + (" — showing the first 12." if er["n_wrong"] > 12 else "."))
        cols = st.columns(6)
        for k, it in enumerate(er["items"]):
            img = np.array(it["image"])
            cols[k % 6].image(np.moveaxis(img, 0, -1) if img.shape[0] == 3 else img[0],
                              caption=f"true {it['true']} → {it['pred']} ({it['confidence']:.0%})",
                              use_container_width=True, clamp=True)
except api.ApiError as e:
    state.fail(e)
