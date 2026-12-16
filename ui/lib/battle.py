"""Live training 'battle' screen and the results/outcome panel."""
import time
from typing import Any, Dict, Optional

import streamlit as st

from . import api, charts, theme


def fmt(value: float, kind: str) -> str:
    return {"pct": f"{value:.1%}", "int": f"{int(value):,}", "float": f"{value:.3f}"}.get(kind, f"{value:.3f}")


def watch(job_id: str, title: str = "Training") -> Dict[str, Any]:
    """Poll a job and redraw live curves until it ends.  Returns the final snapshot."""
    st.markdown(f"#### ⚔️ {theme.esc(title)}")
    st.button("🛑 Stop training", key=f"stop_{job_id}", on_click=lambda: api.stop_job(job_id))
    bar = st.progress(0.0)
    hud = st.empty()
    chart = st.empty()
    log = st.empty()
    lines = []
    seen = 0
    draws = 0        # unique widget key per redraw (polling can repeat the same epoch/state)
    while True:
        s = api.job(job_id)
        h = s["history"]
        done_epochs = len(h["epoch"])
        total = max(1, s["total_epochs"])
        bar.progress(min(1.0, (done_epochs + s["batch_frac"]) / total))
        va = h["val_acc"][-1] if h["val_acc"] else 0
        vl = h["val_loss"][-1] if h["val_loss"] else 0
        ta = h["train_acc"][-1] if h["train_acc"] else 0
        enemy = max(0.0, 1.0 - va)
        hud.markdown(f"""
<div class="battle">
 <div style="display:flex;gap:28px;flex-wrap:wrap">
  <div><div class="muted">EPOCH</div><div class="big">{done_epochs}/{total}</div></div>
  <div><div class="muted">TRAIN ACC</div><div class="big" style="color:#00f5ff">{ta:.1%}</div></div>
  <div><div class="muted">VAL ACC</div><div class="big" style="color:#00ff88">{va:.1%}</div></div>
  <div><div class="muted">VAL LOSS</div><div class="big" style="color:#ff6b2b">{vl:.3f}</div></div>
  <div style="flex:1;min-width:200px"><div class="muted">ERROR DRAGON HP</div>
    <div class="hp"><div style="width:{enemy * 100:.0f}%;background:linear-gradient(90deg,#ef4444,#ff6b2b)"></div></div></div>
 </div></div>""", unsafe_allow_html=True)
        if done_epochs:
            draws += 1
            chart.plotly_chart(charts.learning_curves({"run": h}), use_container_width=True,
                               key=f"live_{job_id}_{draws}")
        while seen < done_epochs:
            lines.append(f"epoch {h['epoch'][seen]:>2}  train {h['train_acc'][seen]:.1%}  val {h['val_acc'][seen]:.1%}  "
                         f"loss {h['train_loss'][seen]:.3f}→{h['val_loss'][seen]:.3f}  ({h['time'][seen]:.1f}s)")
            seen += 1
        if lines:
            log.code("\n".join(lines[-8:]))
        if s["state"] in ("done", "failed", "stopped"):
            bar.progress(1.0)
            return s
        time.sleep(0.4)


def quest_panel(awards: Dict[str, Any]) -> None:
    q = awards.get("quest")
    if not q:
        return
    ev = q["evaluation"]
    p = ev["primary"]
    if ev["passed"]:
        st.balloons() if ev["stars"] == 3 else None
        st.markdown(f"""
<div class="card pop glow" style="--accent:#facc15;text-align:center">
  <div class="big">QUEST CLEARED!</div>{theme.stars_html(ev['stars'])}
  <div class="muted">+{q['xp_gained']} XP · total {q['total_xp']} XP · rank: {theme.esc(q['rank']['title'])}</div>
</div>""", unsafe_allow_html=True)
        if q.get("new_unlocks"):
            st.success("🔓 Unlocked: " + ", ".join(q["new_unlocks"]))
        if q.get("unlocked_next"):
            st.info(f"➡️ Quest {q['unlocked_next']} is now open.")
    else:
        st.markdown('<div class="card" style="border-color:#ef444488"><b>Not yet…</b> '
                    '<span class="muted">Read the objectives below and try a different approach.</span></div>',
                    unsafe_allow_html=True)
    rows = [f"- {'✅' if ok else '⬜'} {'★' * (i + 1)} {p['label']} {p['op']} {fmt(t, p['fmt'])}"
            for i, (t, ok) in enumerate(zip(p["tiers"], p["tiers_hit"]))]
    st.markdown(f"**Result:** {p['label']} = **{fmt(p['value'], p['fmt'])}**\n\n" + "\n".join(rows))
    for g in ev["gates"]:
        st.markdown(f"- {'✅' if g['ok'] else '❌'} Requirement: {g['label']} (yours: {g['value']:.3f})")
    theme.celebrate_achievements(q.get("new_achievements", []))


def outcome(snapshot: Dict[str, Any], show_quest: bool = True) -> None:
    """Metrics, curves and awards for a finished job."""
    if snapshot["state"] == "failed":
        st.markdown(f'<div class="err">❌ Training failed: {theme.esc(snapshot["error"])}</div>', unsafe_allow_html=True)
        return
    s = snapshot.get("summary")
    if not s:
        st.warning("The run was stopped before finishing an epoch.")
        return
    f = s["final"]
    if show_quest:
        quest_panel(snapshot.get("awards", {}))
    cols = st.columns(5)
    cols[0].metric("Test accuracy", f"{f['test_acc']:.1%}")
    cols[1].metric("Validation accuracy", f"{f['val_acc']:.1%}")
    cols[2].metric("Train−val gap", f"{f['gap'] * 100:+.1f} pts")
    cols[3].metric("Parameters", f"{s['n_params']:,}")
    cols[4].metric("Training time", f"{s['train_time']:.1f}s")
    st.plotly_chart(charts.learning_curves({"run": s["history"]}), use_container_width=True,
                    key=f"final_{snapshot['job_id']}")
    run_award = snapshot.get("awards", {}).get("run")
    if run_award:
        if run_award["new_discoveries"]:
            st.markdown("".join(theme.pill(d.replace(":", " · "), "gold") for d in run_award["new_discoveries"])
                        + f' <span class="muted">+{run_award["discovery_xp"]} XP for discovering new tools</span>',
                        unsafe_allow_html=True)
        theme.celebrate_achievements(run_award["new_achievements"])
