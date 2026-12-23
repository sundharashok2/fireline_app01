@echo off
setlocal
cd /d "%~dp0"

if not exist "wheels" mkdir wheels
if exist ".venv\Scripts\pip.exe" (
    .venv\Scripts\pip.exe download -r requirements.txt -d wheels
) else (
    pip download -r requirements.txt -d wheels
)

echo Wheels saved to %CD%\wheels
