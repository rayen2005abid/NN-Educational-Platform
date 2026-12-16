"""Easter eggs (client side).  Server-side ones live in ``backend/game/progress.py``.

* Konami code anywhere in the app  ->  matrix rain + a hidden achievement.
* A pilot called "Neo" wakes up inside the matrix.
* Whispering a word to the Codex reveals a forbidden lesson (see ``content.SECRETS``).
"""
import streamlit as st
import streamlit.components.v1 as components

from . import api, theme

_KONAMI_JS = """
<script>
(function () {
  const P = window.parent;
  if (!P || P.__forgeKonami) return;
  P.__forgeKonami = true;
  const seq = ['ArrowUp','ArrowUp','ArrowDown','ArrowDown','ArrowLeft','ArrowRight','ArrowLeft','ArrowRight','b','a'];
  let i = 0;
  P.document.addEventListener('keydown', function (e) {
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (k === seq[i]) {
      i++;
      if (i === seq.length) {
        i = 0;
        const btn = P.document.querySelector('.st-key-konami_box button');
        if (btn) btn.click();
      }
    } else { i = (k === seq[0]) ? 1 : 0; }
  });
})();
</script>
"""

_RAIN_JS = """
<script>
(function () {
  const P = window.parent, D = P.document;
  if (D.getElementById('forge-rain')) return;
  const c = D.createElement('canvas');
  c.id = 'forge-rain';
  c.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:99999;pointer-events:none;opacity:.88';
  D.body.appendChild(c);
  const ctx = c.getContext('2d');
  const w = c.width = P.innerWidth, h = c.height = P.innerHeight;
  const glyphs = 'ΣΔ∇∂∫λμσθ01ΩπεηβγαRELUCONV0123456789'.split('');
  const size = 16, cols = Math.floor(w / size), drops = Array(cols).fill(0).map(() => Math.random() * -40);
  const t0 = Date.now();
  (function frame() {
    ctx.fillStyle = 'rgba(0,10,5,0.12)'; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#00ff88'; ctx.font = size + 'px monospace';
    drops.forEach((y, i) => {
      ctx.fillText(glyphs[Math.floor(Math.random() * glyphs.length)], i * size, y * size);
      drops[i] = (y * size > h && Math.random() > 0.975) ? 0 : y + 1;
    });
    if (Date.now() - t0 < %(ms)d) requestAnimationFrame(frame);
    else { c.style.transition = 'opacity 1s'; c.style.opacity = 0; setTimeout(() => c.remove(), 1100); }
  })();
})();
</script>
"""


def rain(ms: int = 8000) -> None:
    components.html(_RAIN_JS % {"ms": ms}, height=0)


def install(pilot) -> None:
    """Register the Konami listener (once per browser tab) and handle its trigger."""
    st.markdown("<style>.st-key-konami_box{display:none}</style>", unsafe_allow_html=True)
    with st.container(key="konami_box"):
        fired = st.button("konami", key="konami_btn")
    components.html(_KONAMI_JS, height=0)
    if fired and pilot:
        try:
            r = api.secret(pilot, "konami")
        except api.ApiError:
            r = {"new_achievements": []}
        rain(9000)
        st.toast("↑ ↑ ↓ ↓ ← → ← → B A — +50 XP, you absolute legend", icon="🎮")
        if r["new_achievements"]:
            theme.celebrate_achievements(r["new_achievements"])
    if pilot and pilot.strip().lower() == "neo" and not st.session_state.get("_neo"):
        st.session_state["_neo"] = True
        rain(7000)
        st.toast("Wake up, Neo… the Forge has you.", icon="💊")
