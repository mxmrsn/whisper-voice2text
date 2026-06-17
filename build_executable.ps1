# Build whisper Executable (Windows convenience wrapper around build.py)

Write-Host "Starting build process for whisper..." -ForegroundColor Cyan

if (-not (Test-Path "whisper.spec")) {
    Write-Host "whisper.spec not found in current directory." -ForegroundColor Red
    exit 1
}

# Prefer the project venv's Python; fall back to whatever 'python' is on PATH.
if (Test-Path "venv\Scripts\python.exe") {
    $py = "venv\Scripts\python.exe"
} else {
    $py = "python"
}
Write-Host "Using interpreter: $py" -ForegroundColor DarkGray

# Delegate to the cross-platform build script for a single source of truth.
& $py build.py

if (Test-Path "dist\whisper\whisper.exe") {
    Write-Host "`nBuild Successful!" -ForegroundColor Green
    Write-Host "Executable can be found in: dist\whisper\whisper.exe" -ForegroundColor Green
    Write-Host "Zip the 'dist\whisper' folder to share with friends." -ForegroundColor Cyan
} else {
    Write-Host "`nBuild failed!" -ForegroundColor Red
    exit 1
}
