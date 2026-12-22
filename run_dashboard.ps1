Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Portfolio Analysis Dashboard" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Starting server on http://localhost:8000" -ForegroundColor Green
Write-Host ""
Write-Host "Once started, open your browser and go to:" -ForegroundColor Yellow
Write-Host "http://localhost:8000" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop the server when done." -ForegroundColor Gray
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan

Set-Location -Path "$PSScriptRoot\app"

# Try to find Python
$python = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $python = "py"
} elseif (Test-Path "..\\.venv\\Scripts\\python.exe") {
    $python = "..\\.venv\\Scripts\\python.exe"
}

if ($python) {
    Write-Host "Starting Python HTTP server..." -ForegroundColor Green
    & $python -m http.server 8000
} else {
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    Write-Host "Please install Python from python.org" -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to exit"
}
