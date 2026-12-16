"""Forge Gate: pilot login, quest map, achievements, leaderboard."""
import streamlit as st

from lib import api, state, theme

state.page_setup("Forge Gate", "🏛️", require_pilot=False)

try:
    if "pilot" not in st.session_state:
        theme.hero("CNN FORGE", "Forge a convolutional neural network from raw NumPy — then teach it to see.")
        st.markdown("""
<div class="story" style="--accent:#8b5cf6">
You are an apprentice in the Vision Forge. No frameworks, no shortcuts: every convolution, pooling layer and gradient is
hand-written. Seven realms await — from a blind dense network to the MNIST citadel. Earn XP and stars, unlock new tools,
and master the machinery of deep learning.</div>""", unsafe_allow_html=True)
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("#### Choose your pilot name")
            name = st.text_input("Pilot name", max_chars=24, placeholder="e.g. Ada", label_visibility="collapsed")
            st.caption("Your progress is saved under this name (no password: pick something unique).")
            if st.button("⚡ Enter the Forge", type="primary", disabled=not name.strip()):
                st.session_state["pilot"] = name.strip()
                st.query_params["pilot"] = name.strip()
                st.rerun()
        with c2:
            st.markdown("#### 🏆 Hall of Fame")
            lb = api.leaderboard()
            if lb:
                st.dataframe(lb, hide_index=True, use_container_width=True)
            else:
                st.caption("No pilots yet. Be the first!")
        st.stop()

    pilot = st.session_state["pilot"]
    view = state.view()
    theme.hero("The Forge Gate", "Pick a quest on the map, or experiment freely in the Lab.")
    theme.xp_header(view)

    left, right = st.columns([5, 2])
    with left:
        st.markdown("### 🗺️ Quest map")
        quests = {q["id"]: q for q in api.quests()}
        cols = st.columns(3)
        for i, lv in enumerate(view["levels"]):
            q = quests[lv["id"]]
            with cols[i % 3]:
                cls = "card" + ("" if lv["unlocked"] else " locked")
                best = ""
                if lv["best"] is not None:
                    p = q["primary"]
                    best = f"best: {lv['best']:.1%}" if p["fmt"] == "pct" else f"best: {lv['best']:,.3g}"
                st.markdown(f"""
<div class="{cls}" style="border-top:3px solid {lv['color']}">
  <div style="font-size:1.7rem">{lv['icon'] if lv['unlocked'] else '🔒'}</div>
  <h4>{lv['id']}. {theme.esc(lv['name'])}</h4>
  {theme.stars_html(lv['stars'])}
  <div class="muted">{theme.esc(best) if best else ('+' + str(q['xp']) + ' XP')}</div>
</div>""", unsafe_allow_html=True)
                if st.button("Enter" if lv["unlocked"] else "Locked", key=f"enter_{lv['id']}",
                             disabled=not lv["unlocked"], use_container_width=True):
                    st.session_state["quest_id"] = lv["id"]
                    st.switch_page("pages/1_Quests.py")
    with right:
        st.markdown("### 🧭 Tools")
        st.page_link("pages/2_Lab.py", label="Free Lab — any dataset, any architecture", icon="🧪")
        st.page_link("pages/5_Experiments.py", label="Controlled experiments", icon="⚖️")
        st.page_link("pages/6_Codex.py", label="Codex & Convolution Lab", icon="📜")
        free = st.toggle("🔓 Free mode (unlock every quest)", value=view["player"]["free_mode"],
                         help="Handy for demos: all quests become playable.")
        if free != view["player"]["free_mode"]:
            api.set_free_mode(pilot, free)
            st.rerun()
        st.markdown("### 🏆 Hall of Fame")
        st.dataframe(api.leaderboard(), hide_index=True, use_container_width=True)
        if st.button("Switch pilot"):
            for k in ("pilot", "view", "quest_id", "current_job"):
                st.session_state.pop(k, None)
            st.query_params.clear()
            st.rerun()

    st.markdown("### 🏅 Achievements")
    ach = view["achievements"] + view.get("secrets_earned", [])
    cols = st.columns(5)
    for i, a in enumerate(ach):
        cols[i % 5].markdown(f'<div class="ach {"" if a["earned"] else "off"}"><div class="ic">{a["icon"]}</div>'
                             f'<b>{theme.esc(a["name"])}</b><div class="muted" style="font-size:.72rem">{theme.esc(a["desc"])}</div></div>',
                             unsafe_allow_html=True)
    left = view.get("secrets_remaining", 0)
    if left:
        st.caption(f"🕵️ {left} hidden achievement{'s' if left > 1 else ''} still waiting to be found… "
                   "the Forge rewards the curious.")
    if view["player"].get("pioneer"):
        pn = view["player"]["pioneer"]
        st.markdown(f'<div class="card glow" style="--accent:#a78bfa">🪪 <b>{theme.esc(pn["title"])}</b>'
                    f'<div class="muted">{theme.esc(pn["blurb"])}</div></div>', unsafe_allow_html=True)
    st.markdown(f"### 🧭 Discoveries — {len(view['discoveries'])}/{view['total_discoveries']}")
    st.caption("Every new block type, optimizer and dataset you try for the first time earns +10 XP.")
    st.markdown("".join(theme.pill(d.replace(":", " · "), "ok") for d in view["discoveries"]) or
                '<span class="muted">Nothing discovered yet — run something in the Lab!</span>', unsafe_allow_html=True)
except api.ApiError as e:
    state.fail(e)
