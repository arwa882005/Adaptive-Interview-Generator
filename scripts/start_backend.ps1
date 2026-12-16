# Starts the FastAPI backend with the real models (about 2 minutes to load).
# Usage (project root):  powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1 [-Mock]
param([switch]$Mock)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root "models\.hf_home" }
if ($Mock) { $env:MOCK_MODELS = "1" }
& "$root\.venv\Scripts\python.exe" -m uvicorn server.main:app --app-dir app/backend --host 127.0.0.1 --port 8000
