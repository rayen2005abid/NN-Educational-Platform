"""Select one of the player's finished runs."""
from typing import Any, Dict

import streamlit as st

from . import api


def pick(player: str, key: str) -> Dict[str, Any]:
    rows = api.runs(player)
    if not rows:
        st.info("No finished run yet. Train a network in the Free Lab or a Quest first.")
        st.page_link("pages/2_Lab.py", label="Go to the Free Lab", icon="🧪")
        st.stop()
    ids = [r["job_id"] for r in rows]
    cur = st.session_state.get("current_job")
    idx = ids.index(cur) if cur in ids else 0
    names = {r["job_id"]: f"{r['label']} · {r['dataset']} · {r['n_params']:,} params · test {r['test_acc']:.1%}" for r in rows}
    jid = st.selectbox("Run", ids, index=idx, format_func=lambda j: names[j], key=key)
    st.session_state["current_job"] = jid
    return api.job(jid)
