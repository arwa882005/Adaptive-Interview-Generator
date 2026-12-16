# Starts the React dev server on http://localhost:5173 (forwards /api to the backend on :8000).
$root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $root "app\frontend")
if (-not (Test-Path node_modules)) { npm install --cache D:/ais_tmp/npm-cache --no-audit --no-fund }
npm run dev
