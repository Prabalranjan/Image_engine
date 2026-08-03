@echo off
rem Same app, but with a console window that stays open and shows any error.
rem Use this one if the normal launcher does nothing when you double-click it.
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
