@echo off
rem Double-click this to open the CAD Design Editor window with vector node editing features.
rem It runs the app out of the project's own .venv, so nothing needs installing.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo   Could not find the Python environment at:
    echo     %~dp0.venv
    echo.
    echo   Recreate it with:
    echo     py -3.12 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -e .[viz] PySide6-Essentials
    echo.
    pause
    exit /b 1
)

rem pythonw = no console window. Pass a file path to open it straight away.
start "" ".venv\Scripts\pythonw.exe" -m gui %*
