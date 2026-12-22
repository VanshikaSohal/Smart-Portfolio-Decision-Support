@echo off
echo ========================================
echo Portfolio Analysis Dashboard
echo ========================================
echo.
echo Starting server on http://localhost:8000
echo.
echo Once the server starts, open your browser and go to:
echo http://localhost:8000
echo.
echo Press Ctrl+C to stop the server when done.
echo.
echo ========================================

cd /d "%~dp0app"

REM Try different Python commands
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python -m http.server 8000
    goto :end
)

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -m http.server 8000
    goto :end
)

REM Try virtual environment
if exist "..\\.venv\\Scripts\\python.exe" (
    ..\\.venv\\Scripts\\python.exe -m http.server 8000
    goto :end
)

echo ERROR: Python not found!
echo Please install Python from python.org
echo.
pause

:end
