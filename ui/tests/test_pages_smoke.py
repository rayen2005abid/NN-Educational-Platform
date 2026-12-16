"""UI smoke test: every page must render without raising (needs the backend on :8000).

Run:  cd ui && python -m pytest tests -q
"""
import os
import sys

import pytest
import requests
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

API = os.environ.get("FORGE_API_URL", "http://localhost:8000")
try:
    requests.get(API + "/health", timeout=2)
    BACKEND_UP = True
except Exception:
    BACKEND_UP = False

pytestmark = pytest.mark.skipif(not BACKEND_UP, reason="backend not running on :8000")

PAGES = ["pages/1_Quests.py", "pages/2_Lab.py", "pages/3_Results.py", "pages/4_Inspector.py",
         "pages/5_Experiments.py", "pages/6_Codex.py"]


def run(path: str, pilot: str = "ui-smoke") -> AppTest:
    """Start from the real entrypoint (Forge.py) and navigate, like a browser would."""
    at = AppTest.from_file(os.path.join(ROOT, "Forge.py"), default_timeout=90)
    at.session_state["pilot"] = pilot
    at.run()
    if path != "Forge.py":
        at.switch_page(path).run()
    return at


def _button(at, text):
    return next(b for b in at.button if text in b.label)


def test_lab_training_flow_then_results_and_inspector():
    """Click Train in the Lab, then open Results and Inspector on the finished run."""
    at = run("pages/2_Lab.py", pilot="ui-flow")
    assert not at.exception, at.exception
    _button(at, "Train").click().run()
    assert not at.exception, at.exception
    assert any("Test accuracy" in m.label for m in at.metric)
    for page in ("pages/3_Results.py", "pages/4_Inspector.py"):
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)
        assert not at.info, f"{page} still shows the empty-state message"


def test_quest_flow_renders_outcome():
    at = run("pages/1_Quests.py", pilot="ui-quest")
    assert not at.exception, at.exception
    _button(at, "Launch training").click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "QUEST CLEARED" in text or "Not yet" in text


def test_gate_without_pilot_shows_login():
    at = AppTest.from_file(os.path.join(ROOT, "Forge.py"), default_timeout=60).run()
    assert not at.exception
    assert any("pilot" in t.label.lower() for t in at.text_input)


def test_gate_with_pilot():
    at = run("Forge.py")
    assert not at.exception, at.exception


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run(page)
    assert not at.exception, at.exception
