# Start the CNN Forge backend (port 8000) and UI (port 8501) on Windows.
#   .\scripts\dev.ps1            (uses .venv if present)
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$api = Start-Process -PassThru -NoNewWindow -WorkingDirectory (Join-Path $root "backend") `
    -FilePath $py -ArgumentList "-m", "uvicorn", "server:app", "--port", "8000"
try {
    Set-Location (Join-Path $root "ui")
    & $py -m streamlit run Forge.py --server.port 8501
} finally {
    if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id }
}
