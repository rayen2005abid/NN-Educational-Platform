@echo off
rem CNN Forge - one-click launcher (Windows).
rem First run: creates .venv and installs dependencies. Then starts the API (:8000) and the UI (:8501).
rem Close the "CNN Forge API" window (or press Ctrl+C here) to stop everything.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment...
    py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.13 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo [error] Could not create the virtual environment. Install Python 3.11 or 3.12 from python.org.
        pause & exit /b 1
    )
)

set PY=.venv\Scripts\python.exe
if not exist ".venv\.deps_ok" (
    echo [setup] Installing dependencies ^(first run only, ~1 min^)...
    "%PY%" -m pip install -q --upgrade pip
    "%PY%" -m pip install -q -r requirements.txt
    if errorlevel 1 ( echo [error] pip install failed. & pause & exit /b 1 )
    echo ok> .venv\.deps_ok
)

echo [run] Starting API on http://localhost:8000 ...
start "CNN Forge API" /D "%~dp0backend" "%~dp0%PY%" -m uvicorn server:app --port 8000

echo [run] Starting UI on http://localhost:8501 ...
cd ui
"..\%PY%" -m streamlit run Forge.py --server.port 8501

echo [stop] Shutting down the API...
taskkill /FI "WINDOWTITLE eq CNN Forge API*" /T /F >nul 2>&1
endlocal
