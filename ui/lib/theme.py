"""Visual identity: dark 'forge' look, neon accents, game widgets (XP bar, stars, cards)."""
import html
from typing import Any, Dict, List

import streamlit as st

CYAN, VIOLET, ORANGE, GREEN, RED, GOLD = "#00f5ff", "#8b5cf6", "#ff6b2b", "#00ff88", "#ef4444", "#facc15"

CSS = """
<style>
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #14204a55, transparent), #0a0f1e; color:#e2e8f0; }
.block-container { max-width: 1320px; padding-top: 1.2rem; }
[data-testid="stSidebar"] { background:#0d1424; border-right:1px solid #1f2d48; }
h1,h2,h3 { letter-spacing:.02em; }
.stButton>button, .stDownloadButton>button { border:1px solid #00f5ff88; border-radius:10px; font-weight:600;
  background:linear-gradient(135deg,#00f5ff18,#8b5cf622); color:#00f5ff; transition:all .15s; }
.stButton>button:hover { box-shadow:0 0 16px #00f5ff66; transform:translateY(-1px); border-color:#00f5ff; }
.stButton>button[kind="primary"] { background:linear-gradient(135deg,#00f5ff,#8b5cf6); color:#0a0f1e; border:none;
  font-weight:800; box-shadow:0 0 22px #00f5ff55; }
.card { background:#111827; border:1px solid #1f2d48; border-radius:14px; padding:14px 16px; margin-bottom:10px; }
.card.locked { opacity:.45; filter:grayscale(.7); }
.card h4 { margin:0 0 4px 0; }
.muted { color:#7b8aa5; font-size:.85rem; }
.pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; border:1px solid #2a3b5e;
  color:#9fb0cc; margin:0 4px 4px 0; }
.pill.ok { border-color:#00ff8866; color:#00ff88; } .pill.bad { border-color:#ef444488; color:#ef4444; }
.pill.gold { border-color:#facc1566; color:#facc15; }
.hero { background:linear-gradient(120deg,#0e1a3a,#1a1040 60%,#2a0f1c); border:1px solid #25365f; border-radius:18px;
  padding:22px 26px; margin-bottom:14px; position:relative; overflow:hidden; }
.hero .hero-ic { -webkit-text-fill-color:initial; background:none; margin-right:4px; }
.hero:after { content:""; position:absolute; inset:0; background:repeating-linear-gradient(0deg,#ffffff06 0 1px,transparent 1px 4px); pointer-events:none; }
.hero h1 { margin:0; font-size:2rem; background:linear-gradient(90deg,#00f5ff,#8b5cf6,#ff6b2b); -webkit-background-clip:text;
  -webkit-text-fill-color:transparent; }
.xpbar { height:14px; border-radius:99px; background:#0d1424; border:1px solid #1f2d48; overflow:hidden; }
.xpfill { height:100%; background:linear-gradient(90deg,#00f5ff,#8b5cf6); box-shadow:0 0 12px #00f5ffaa; transition:width .6s; }
.stars { font-size:1.15rem; letter-spacing:2px; } .star-on{color:#facc15;text-shadow:0 0 8px #facc15aa;} .star-off{color:#2a3b5e;}
.story { border-left:4px solid var(--accent,#00f5ff); background:#0e1527; padding:12px 16px; border-radius:0 12px 12px 0;
  font-style:italic; color:#cbd5e1; }
.battle { background:#0b1222; border:1px solid #1f2d48; border-radius:14px; padding:12px 16px; font-family:monospace; }
.hp { height:12px; border-radius:6px; background:#1b2540; overflow:hidden; } .hp>div{height:100%;transition:width .3s;}
.big { font-size:1.9rem; font-weight:800; line-height:1.1; }
.ach { text-align:center; padding:10px 6px; border-radius:12px; border:1px solid #1f2d48; background:#111827; height:128px; }
.ach.off { opacity:.35; filter:grayscale(1); } .ach .ic { font-size:1.8rem; }
.pop { animation: pop .5s ease-out; } @keyframes pop { 0%{transform:scale(.6);opacity:0} 70%{transform:scale(1.08)} 100%{transform:scale(1);opacity:1} }
.glow { animation: glow 2s ease-in-out infinite; } @keyframes glow { 50%{box-shadow:0 0 22px var(--accent,#00f5ff)} }
.err { border:1px solid #ef444477; background:#ef444414; border-radius:10px; padding:10px 14px; color:#fca5a5; }
.warn { border:1px solid #facc1577; background:#facc1512; border-radius:10px; padding:8px 12px; color:#fde68a; font-size:.85rem; }
.shape { font-family:monospace; color:#00f5ff; font-size:.8rem; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(s: Any) -> str:
    return html.escape(str(s))


def stars_html(n: int, total: int = 3) -> str:
    return '<span class="stars">' + "".join(
        f'<span class="{"star-on" if i < n else "star-off"}">★</span>' for i in range(total)) + "</span>"


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def xp_header(view: Dict[str, Any]) -> None:
    p = view["player"]
    rank = p["rank"]
    floor, nxt = rank["floor"], rank["next_at"]
    pct = 100 if nxt is None else min(100, 100 * (p["xp"] - floor) / max(1, nxt - floor))
    to_go = "MAX RANK" if nxt is None else f"{nxt - p['xp']} XP to next rank"
    st.markdown(f"""
<div class="card" style="display:flex;gap:18px;align-items:center;flex-wrap:wrap">
  <div style="font-size:2rem">🧑‍🔬</div>
  <div style="min-width:180px"><div class="big" style="font-size:1.2rem">{esc(p['name'])}</div>
    <div class="muted">{esc(rank['title'])}</div></div>
  <div style="flex:1;min-width:220px">
    <div style="display:flex;justify-content:space-between" class="muted"><span>{p['xp']} XP</span><span>{to_go}</span></div>
    <div class="xpbar"><div class="xpfill" style="width:{pct:.0f}%"></div></div></div>
  <div class="muted">⭐ {view['total_stars']}/21 &nbsp; 🧭 {len(view['discoveries'])}/{view['total_discoveries']} &nbsp;
    🏅 {sum(a['earned'] for a in view['achievements'])}/{len(view['achievements'])}</div>
</div>""", unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    # A leading emoji is rendered outside the gradient-clipped text, otherwise it becomes a flat silhouette.
    icon, _, rest = title.partition(" ")
    if icon and not icon[0].isascii() and rest:
        head = f'<span class="hero-ic">{esc(icon)}</span> {esc(rest)}'
    else:
        head = esc(title)
    st.markdown(f'<div class="hero"><h1>{head}</h1><div class="muted" style="margin-top:6px">{esc(subtitle)}</div></div>',
                unsafe_allow_html=True)


def celebrate_achievements(new: List[Dict[str, str]]) -> None:
    for a in new:
        st.toast(f"{a['icon']} Achievement unlocked: {a['name']}", icon="🏅")
        st.markdown(f'<div class="card pop glow" style="--accent:#facc15"><b>{a["icon"]} {esc(a["name"])}</b>'
                    f'<div class="muted">{esc(a["desc"])}</div></div>', unsafe_allow_html=True)
