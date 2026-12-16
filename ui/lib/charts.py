"""Plotly figures: architecture diagram, learning curves, confusion matrix, feature maps."""
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG, PAPER, GRID = "#0a0f1e", "#111827", "#1f2d48"
COLORS = {"conv": "#00f5ff", "maxpool": "#ff6b2b", "minpool": "#f472b6", "avgpool": "#facc15", "flatten": "#8b5cf6",
          "gap": "#a78bfa", "dense": "#00ff88", "softmax": "#ef4444", "input": "#94a3b8"}
SERIES = ["#00f5ff", "#ff6b2b", "#00ff88", "#f472b6", "#facc15", "#a78bfa"]
ACT_TYPES = {"relu", "leaky_relu", "sigmoid", "tanh"}


def _layout(fig: go.Figure, h: int = 360, **kw) -> go.Figure:
    fig.update_layout(plot_bgcolor=BG, paper_bgcolor=PAPER, font=dict(color="#e2e8f0", size=11), height=h,
                      margin=dict(l=40, r=20, t=36, b=36), legend=dict(bgcolor=PAPER), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def architecture_diagram(report: Dict[str, Any]) -> go.Figure:
    """Stack of 'volumes': height ~ spatial size, thickness ~ channels."""
    fig = go.Figure()
    rows = [{"type": "input", "layer": "Input", "output_shape": report["input_shape"]}]
    for r in report["layers"]:
        if r["type"] in ACT_TYPES:
            rows[-1]["layer"] += f" +{r['type']}"
            continue
        rows.append(r)
    x = 0.0
    prev_right = None
    for r in rows:
        shape = r.get("output_shape") or r["input_shape"]
        if len(shape) == 3:
            c, h, w = shape
            height = 24 + min(h, 32) * 4.2
            width = 14 + 9 * math.log2(c + 1)
        else:
            n = shape[0]
            height = 30 + 22 * math.log2(n + 1)
            width = 12
        color = COLORS.get(r["type"], "#64748b")
        failed = bool(r.get("error"))
        fig.add_shape(type="rect", x0=x, x1=x + width, y0=-height / 2, y1=height / 2,
                      fillcolor=("#ef4444" if failed else color), opacity=0.55,
                      line=dict(color="#ef4444" if failed else color, width=2))
        if prev_right is not None:
            fig.add_annotation(x=x, y=0, ax=prev_right, ay=0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor="#475569")
        label = r["layer"].split(" +")[0]
        shape_txt = "×".join(str(s) for s in shape) if r.get("output_shape") else "✗"
        fig.add_annotation(x=x + width / 2, y=-height / 2 - 12, text=f"<b>{label}</b><br>{shape_txt}", showarrow=False,
                           font=dict(size=10, color="#cbd5e1"), yanchor="top")
        prev_right = x + width
        x += width + 38
    fig.update_xaxes(visible=False, range=[-10, x])
    fig.update_yaxes(visible=False, range=[-210, 150], scaleanchor=None)
    fig.update_layout(showlegend=False, plot_bgcolor=BG, paper_bgcolor=PAPER, height=290,
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def learning_curves(histories: Dict[str, Dict[str, List[float]]], show_train: bool = True) -> go.Figure:
    """Loss (top) and accuracy (bottom); one colour per run."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Loss", "Accuracy"))
    for i, (name, h) in enumerate(histories.items()):
        col = SERIES[i % len(SERIES)]
        ep = h.get("epoch", [])
        if show_train:
            fig.add_scatter(x=ep, y=h.get("train_loss", []), name=f"{name} · train", line=dict(color=col, dash="dot"),
                            legendgroup=name, row=1, col=1)
            fig.add_scatter(x=ep, y=h.get("train_acc", []), name=f"{name} · train", line=dict(color=col, dash="dot"),
                            legendgroup=name, showlegend=False, row=2, col=1)
        fig.add_scatter(x=ep, y=h.get("val_loss", []), name=f"{name} · val", line=dict(color=col, width=3),
                        legendgroup=name, row=1, col=1)
        fig.add_scatter(x=ep, y=h.get("val_acc", []), name=f"{name} · val", line=dict(color=col, width=3),
                        legendgroup=name, showlegend=False, row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_yaxes(range=[0, 1.02], row=2, col=1)
    return _layout(fig, 420)


def confusion_heatmap(cm: Sequence[Sequence[int]], names: Sequence[str]) -> go.Figure:
    a = np.asarray(cm)
    norm = a / np.maximum(a.sum(axis=1, keepdims=True), 1)
    fig = go.Figure(go.Heatmap(z=norm, x=list(names), y=list(names), colorscale=[[0, "#0a0f1e"], [1, "#00f5ff"]],
                               text=a, texttemplate="%{text}", zmin=0, zmax=1, showscale=False,
                               hovertemplate="true %{y} → predicted %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="True class")
    fig.update_xaxes(title="Predicted class", side="bottom")
    return _layout(fig, 380)


def image_fig(img: Sequence, title: str = "", h: int = 190, cmap: str = "Gray") -> go.Figure:
    """Single image/feature map. ``img`` is HxW, or CxHxW (1 or 3 channels)."""
    a = np.asarray(img, dtype=float)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3:                       # colour
        rgb = (np.clip(np.moveaxis(a[:3], 0, -1), 0, 1) * 255).astype(np.uint8)
        fig = go.Figure(go.Image(z=rgb))
    else:
        fig = go.Figure(go.Heatmap(z=a, colorscale=cmap, showscale=False))
        fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(title=dict(text=title, font=dict(size=11)), height=h, margin=dict(l=2, r=2, t=26, b=2),
                      paper_bgcolor=PAPER, plot_bgcolor=BG)
    return fig


def prob_bars(probs: Sequence[float], names: Sequence[str], pred: int, true: Optional[int] = None) -> go.Figure:
    colors = ["#00ff88" if i == pred else "#334155" for i in range(len(probs))]
    if true is not None and true != pred:
        colors[true] = "#ef4444"
    fig = go.Figure(go.Bar(x=list(names), y=list(probs), marker_color=colors, text=[f"{p:.0%}" for p in probs],
                           textposition="outside"))
    fig.update_yaxes(range=[0, 1.15], title="Probability")
    return _layout(fig, 280)


def comparison_bars(rows: List[Dict[str, Any]], metric: str, title: str, fmt: str = ".3f") -> go.Figure:
    fig = go.Figure(go.Bar(x=[r["label"] for r in rows], y=[r[metric] for r in rows],
                           marker_color=SERIES[:len(rows)], text=[format(r[metric], fmt) for r in rows],
                           textposition="outside"))
    fig.update_layout(title=title)
    return _layout(fig, 300)
