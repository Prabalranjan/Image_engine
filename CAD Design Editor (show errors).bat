@echo off
rem CAD Design Editor app with a console window that stays open and shows any error output.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Could not find .venv\Scripts\python.exe in %~dp0
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m gui %*
echo.
echo --- the app has closed (exit code %errorlevel%) ---
pause
