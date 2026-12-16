"""Interactive architecture builder with a live dimension checker."""
import copy
import itertools
from typing import Any, Dict, List, Optional

import streamlit as st

from . import api, charts, theme

_uid = itertools.count(1)


def _blank(btype: str, cat: Dict[str, Any]) -> Dict[str, Any]:
    b: Dict[str, Any] = {"type": btype, "uid": next(_uid)}
    for p, spec in cat["blocks"][btype]["params"].items():
        b[p] = spec["default"]
    return b


def init(key: str, starter: Optional[List[Dict[str, Any]]], cat: Dict[str, Any], force: bool = False) -> None:
    if force or f"{key}_blocks" not in st.session_state:
        st.session_state[f"{key}_blocks"] = [{**copy.deepcopy(b), "uid": next(_uid)} for b in (starter or [])]


def blocks(key: str) -> List[Dict[str, Any]]:
    return st.session_state.get(f"{key}_blocks", [])


def clean(key: str) -> List[Dict[str, Any]]:
    """Blocks as sent to the API (no UI ids)."""
    return [{k: v for k, v in b.items() if k != "uid"} for b in blocks(key)]


def _move(key: str, i: int, d: int) -> None:
    bl = st.session_state[f"{key}_blocks"]
    if 0 <= i + d < len(bl):
        bl[i], bl[i + d] = bl[i + d], bl[i]


def _delete(key: str, i: int) -> None:
    del st.session_state[f"{key}_blocks"][i]


def _add(key: str, cat: Dict[str, Any]) -> None:
    t = st.session_state.get(f"{key}_new")
    if t:
        st.session_state[f"{key}_blocks"].append(_blank(t, cat))


def _shape_by_block(report: Optional[Dict[str, Any]]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for r in (report or {}).get("layers", []):
        if r.get("output_shape"):
            out[r["block"]] = "×".join(str(s) for s in r["output_shape"])
        elif r.get("error"):
            out[r["block"]] = "✗"
    return out


def editor(key: str, cat: Dict[str, Any], allowed: List[str], report: Optional[Dict[str, Any]] = None) -> None:
    """Render the block list (with edit / move / delete controls)."""
    shapes = _shape_by_block(report)
    bad_block = (report or {}).get("error_block")
    bl = st.session_state[f"{key}_blocks"]
    if not bl:
        st.markdown('<div class="muted">No blocks yet. Add a block below, or pick a starter template.</div>',
                    unsafe_allow_html=True)
    for i, b in enumerate(bl):
        spec = cat["blocks"][b["type"]]
        color = charts.COLORS.get(b["type"], "#64748b")
        err = " ✗" if bad_block == i else ""
        with st.container(border=True):
            c = st.columns([2.2, 6, 1.6, 0.7, 0.7, 0.7])
            c[0].markdown(f'<span style="color:{color};font-weight:700">{i + 1}. {spec["title"]}</span>',
                          unsafe_allow_html=True)
            with c[1]:
                params = spec["params"]
                if params:
                    cols = st.columns(len(params))
                    for col, (p, ps) in zip(cols, params.items()):
                        wkey = f"{key}_{b['uid']}_{p}"
                        if "choices" in ps:
                            opts = ps["choices"]
                            cur = b.get(p, ps["default"])
                            b[p] = col.selectbox(p.replace("_", " "), opts, index=opts.index(cur) if cur in opts else 0,
                                                 key=wkey)
                        else:
                            b[p] = int(col.number_input(p.replace("_", " "), ps["min"], ps["max"],
                                                        int(b.get(p, ps["default"])), key=wkey))
                else:
                    st.caption({"flatten": "Unrolls (C,H,W) into one vector.",
                                "gap": "Averages each feature map to a single number."}.get(b["type"], ""))
            c[2].markdown(f'<span class="shape">{shapes.get(i, "")}{err}</span>', unsafe_allow_html=True)
            c[3].button("↑", key=f"{key}_up{b['uid']}", on_click=_move, args=(key, i, -1))
            c[4].button("↓", key=f"{key}_dn{b['uid']}", on_click=_move, args=(key, i, +1))
            c[5].button("✕", key=f"{key}_rm{b['uid']}", on_click=_delete, args=(key, i))
    a, b_ = st.columns([3, 1])
    a.selectbox("Add a block", allowed, key=f"{key}_new", format_func=lambda t: cat["blocks"][t]["title"],
                label_visibility="collapsed")
    b_.button("＋ Add block", key=f"{key}_add", on_click=_add, args=(key, cat), use_container_width=True)


def checker(report: Optional[Dict[str, Any]]) -> None:
    """Dimension-compatibility banner, diagram and per-layer table."""
    if report is None:
        return
    c, h, w = report["input_shape"]
    st.markdown(f'<span class="pill">input {c}×{h}×{w}</span><span class="pill">{report["num_classes"]} classes → '
                f'output layer auto-sized</span>', unsafe_allow_html=True)
    if report["ok"]:
        st.markdown(
            f'<span class="pill ok">✓ dimensions compatible</span>'
            f'<span class="pill gold">{report["total_params"]:,} trainable parameters</span>'
            f'<span class="pill">{report["total_macs"]:,} MACs / image</span>'
            f'<span class="pill">≈ {report.get("estimated_seconds", 0):.0f}s to train</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="err">✗ <b>Incompatible layers.</b> {theme.esc(report["error"])}</div>',
                    unsafe_allow_html=True)
    for w_ in report.get("warnings", []):
        st.markdown(f'<div class="warn">⚠ {theme.esc(w_)}</div>', unsafe_allow_html=True)
    st.plotly_chart(charts.architecture_diagram(report), use_container_width=True, key=f"diag_{id(report)}")
    with st.expander("Tensor shapes, parameters and receptive field per layer"):
        st.dataframe([{
            "layer": r["layer"], "in": "×".join(map(str, r["input_shape"])),
            "out": "×".join(map(str, r["output_shape"])) if r.get("output_shape") else "✗",
            "params": r["params"], "MACs": r["macs"], "receptive field": r["receptive_field"],
        } for r in report["layers"]], use_container_width=True, hide_index=True)


def analyze(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        return api.analyze(cfg)
    except api.ApiError as e:
        st.markdown(f'<div class="err">⚠️ {theme.esc(e)}</div>', unsafe_allow_html=True)
        return None
