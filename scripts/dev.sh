#!/usr/bin/env bash
# Start the CNN Forge backend (port 8000) and UI (port 8501) on Linux/macOS/Codespaces.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
[ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
(cd "$ROOT/backend" && "$PY" -m uvicorn server:app --host 0.0.0.0 --port 8000) &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
cd "$ROOT/ui"
"$PY" -m streamlit run Forge.py --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false
