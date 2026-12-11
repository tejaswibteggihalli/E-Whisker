@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0launch.py"
) else (
    py -3.11 "%~dp0launch.py"
)
if errorlevel 1 (
    echo.
    echo The dashboard could not start. The error is shown above.
    pause
)
endlocal
