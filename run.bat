@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
)

if exist "wheels" (
    echo Installing dependencies offline from local wheels folder...
    .venv\Scripts\pip.exe install --no-index --find-links=wheels -r requirements.txt
) else (
    echo Installing dependencies from PyPI...
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo Starting Fireline...
.venv\Scripts\python.exe run_app.py %*
