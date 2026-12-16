"""Page setup, pilot identity and shared sidebar."""
from typing import Any, Dict, Optional

import streamlit as st

from . import api, eggs, theme


def page_setup(title: str, icon: str, require_pilot: bool = True) -> Optional[str]:
    st.set_page_config(page_title=f"{title} · CNN Forge", page_icon=icon, layout="wide")
    theme.inject()
    pilot = st.session_state.get("pilot") or st.query_params.get("pilot")
    if pilot:
        st.session_state["pilot"] = pilot
        st.query_params["pilot"] = pilot
    _sidebar()
    eggs.install(pilot)
    if require_pilot and not pilot:
        theme.hero("CNN FORGE", "Choose a pilot name at the Forge Gate to begin.")
        st.page_link("Forge.py", label="Go to the Forge Gate", icon="🏛️")
        st.stop()
    return pilot


def view(refresh: bool = True) -> Optional[Dict[str, Any]]:
    pilot = st.session_state.get("pilot")
    if not pilot:
        return None
    if refresh or "view" not in st.session_state:
        try:
            st.session_state["view"] = api.player_view(pilot)
        except api.ApiError as e:
            st.markdown(f'<div class="err">{theme.esc(e)}</div>', unsafe_allow_html=True)
            st.stop()
    return st.session_state["view"]


def _sidebar() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ CNN FORGE")
        st.caption("A from-scratch convolutional network lab, played as a game.")
        pilot = st.session_state.get("pilot")
        if pilot:
            st.markdown(f"**Pilot:** {theme.esc(pilot)}")
        st.page_link("Forge.py", label="Forge Gate", icon="🏛️")
        st.page_link("pages/1_Quests.py", label="Quests", icon="⚔️")
        st.page_link("pages/2_Lab.py", label="Free Lab", icon="🧪")
        st.page_link("pages/3_Results.py", label="Results & Predict", icon="📊")
        st.page_link("pages/4_Inspector.py", label="Inspector", icon="🔬")
        st.page_link("pages/5_Experiments.py", label="Experiments", icon="⚖️")
        st.page_link("pages/6_Codex.py", label="Codex", icon="📜")


def fail(e: Exception) -> None:
    st.markdown(f'<div class="err">⚠️ {theme.esc(e)}</div>', unsafe_allow_html=True)
