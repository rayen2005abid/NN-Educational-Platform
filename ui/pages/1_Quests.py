"""Quests: guided levels with a restricted toolbox, server-judged objectives and star ratings."""
import streamlit as st

from lib import api, battle, builder, charts, configform, content, state, theme

pilot = state.page_setup("Quests", "⚔️")
try:
    view = state.view()
    cat = api.catalog()
    quests = {q["id"]: q for q in api.quests()}
    unlocked = [l["id"] for l in view["levels"] if l["unlocked"]]
    qid = st.session_state.get("quest_id", unlocked[-1])
    if qid not in unlocked:
        qid = unlocked[-1]
    qid = st.selectbox("Quest", unlocked, index=unlocked.index(qid),
                       format_func=lambda i: f"{quests[i]['icon']}  {i}. {quests[i]['name']}")
    st.session_state["quest_id"] = qid
    q = quests[qid]
    lv = next(l for l in view["levels"] if l["id"] == qid)
    tb = q["toolbox"]
    p = q["primary"]

    theme.hero(f"{q['icon']}  {q['name']}", f"Quest {qid} of {len(quests)} · reward {q['xp']} XP + 25 XP per star")
    theme.xp_header(view)
    st.markdown(f'<div class="story" style="--accent:{q["color"]}">{theme.esc(q["story"])}</div>', unsafe_allow_html=True)

    a, b = st.columns([3, 2])
    with a:
        st.markdown("#### 🎯 Objectives")
        tiers = " · ".join(f"{'★' * (i + 1)} {battle.fmt(t, p['fmt'])}" for i, t in enumerate(p["tiers"]))
        st.markdown(f"**{p['label']}** `{p['op']}` — {tiers}")
        for g in q["gates"]:
            st.markdown(f"- 🔒 Required: {g['label']}")
        st.markdown(f"Your record: {theme.stars_html(lv['stars'])}", unsafe_allow_html=True)
    with b:
        st.markdown("#### 🧰 Toolbox")
        if tb.get("fixed_blocks") is not None:
            st.markdown(theme.pill("architecture fixed", "gold"), unsafe_allow_html=True)
        else:
            st.markdown("".join(theme.pill(t) for t in tb["blocks"]), unsafe_allow_html=True)
        st.markdown("".join(theme.pill(o) for o in tb["optimizers"]) +
                    theme.pill(f"≤ {tb['max_epochs']} epochs", "gold") +
                    theme.pill("weight decay" if tb["weight_decay"] else "no weight decay") +
                    theme.pill("init choice" if tb["init"] else "He init"), unsafe_allow_html=True)
        ds = q["dataset"]
        st.markdown(theme.pill(f"dataset: {ds['dataset']}") + theme.pill(f"{ds.get('n_train', 'default')} train images"),
                    unsafe_allow_html=True)
    with st.expander("📜 Codex for this quest"):
        for cid in q["codex"]:
            c = content.CODEX[cid]
            st.markdown(f"**{c['icon']} {c['title']}** — {c['text']}")
            for tex in c["latex"]:
                st.latex(tex)
    with st.expander("💡 Hint"):
        st.write(q["hint"])

    st.divider()
    key = f"q{qid}"
    if tb.get("fixed_blocks") is not None:
        blocks = tb["fixed_blocks"]
        st.markdown("#### 🏗️ Architecture (fixed by the Guild)")
    else:
        blocks = None
        builder.init(key, q["starter"], cat)
        st.markdown("#### 🏗️ Build your network")
        top = st.columns([1, 1, 4])
        if top[0].button("↺ Starter", key=f"{key}_reset", help="Reset to the suggested starting blocks"):
            builder.init(key, q["starter"], cat, force=True)
            st.rerun()
        if top[1].button("🗑 Clear", key=f"{key}_clear"):
            builder.init(key, [], cat, force=True)
            st.rerun()
        blocks = builder.clean(key)

    ds_cfg = {**q["dataset"], "blocks": blocks}
    report = builder.analyze(ds_cfg)
    if tb.get("fixed_blocks") is None:
        builder.editor(key, cat, tb["blocks"], report)
        blocks = builder.clean(key)
        ds_cfg = {**q["dataset"], "blocks": blocks}
        report = builder.analyze(ds_cfg)
    builder.checker(report)

    st.markdown("#### ⚙️ Training")
    train_cfg = configform.training_form(key, cat, tb)
    cfg = {**ds_cfg, **train_cfg}

    ok = bool(report and report["ok"]) and len(blocks) > 0
    if st.button("⚔️ Launch training", type="primary", disabled=not ok, key=f"{key}_go"):
        try:
            job = api.start_training(pilot, cfg, level_id=qid, label=f"Quest {qid}")
            st.session_state["quest_result"] = None
            snap = battle.watch(job["job_id"], f"Quest {qid}: {q['name']}")
            st.session_state["current_job"] = job["job_id"]
            st.session_state["quest_result"] = (qid, snap)
            state.view()
        except api.ApiError as e:
            state.fail(e)
    res = st.session_state.get("quest_result")
    if res and res[0] == qid:
        st.divider()
        battle.outcome(res[1])
        st.page_link("pages/3_Results.py", label="Open full results, confusion matrix & prediction", icon="📊")
        st.page_link("pages/4_Inspector.py", label="Inspect filters and feature maps", icon="🔬")
except api.ApiError as e:
    state.fail(e)
