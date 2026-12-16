"""Take a screenshot of every page of the running UI (for the report and as a visual regression check).

    python scripts/screenshots.py [--base http://localhost:8501] [--pilot Demo] [--out docs/screens]

Needs `pip install playwright` and a browser: either `playwright install chromium`, or any installed
chrome-headless-shell / Chrome passed with --exe.  Also reports Streamlit exceptions found on each page.
"""
import argparse
import glob
import os
import time

from playwright.sync_api import sync_playwright

PAGES = ["Quests", "Lab", "Results", "Inspector", "Experiments", "Codex"]


def find_exe():
    pattern = os.path.expanduser(r"~\AppData\Local\ms-playwright\chromium_headless_shell-*\*\chrome-headless-shell.exe")
    found = sorted(glob.glob(pattern))
    return found[-1] if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8501")
    ap.add_argument("--pilot", default="Demo")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "docs", "screens"))
    ap.add_argument("--exe", default=None, help="path of a Chromium executable (default: Playwright's, else a cached one)")
    ap.add_argument("--wait", type=float, default=8.0, help="seconds to let each page settle")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    problems = 0
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:
            browser = p.chromium.launch(executable_path=a.exe or find_exe())
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        targets = [("00_gate", "")] + [(f"{i:02d}_{n}", n) for i, n in enumerate(PAGES, 1)]
        for fname, route in targets:
            page.goto(f"{a.base}/{route}?pilot={a.pilot}", wait_until="networkidle")
            time.sleep(a.wait)
            text = page.inner_text("body")
            bad = [l for l in text.splitlines() if "Traceback" in l or l.startswith(("Exception", "AttributeError", "KeyError"))]
            problems += bool(bad)
            print(f"{fname:16s}", "OK" if not bad else f"EXCEPTION: {bad[:2]}")
            page.screenshot(path=os.path.join(a.out, fname + ".png"), full_page=True)
        browser.close()
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
