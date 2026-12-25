# Rebuild everything after downloading more dictionary videos.
# Usage (from PSL-agent folder):  powershell -ExecutionPolicy Bypass -File scripts\rebuild_all.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
Set-Location (Join-Path $PSScriptRoot "..")

& $py scripts\build_dataset.py --workers 6          # MediaPipe features + sign segments (resumable)
if ($LASTEXITCODE) { throw "build_dataset failed" }
& $py scripts\train.py --mode calib --epochs 80     # honest accuracy + unknown-sign thresholds
if ($LASTEXITCODE) { throw "calibration failed" }
& $py scripts\train.py --mode final --epochs 80     # model used by the app (auto-reloaded)
if ($LASTEXITCODE) { throw "final training failed" }
Write-Host "Done. Results in models\calibration.json"
