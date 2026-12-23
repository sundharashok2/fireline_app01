@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pyinstaller.exe" (
    set PYI=.venv\Scripts\pyinstaller.exe
) else (
    set PYI=pyinstaller
)

%PYI% --noconfirm --onefile --name Fireline ^
  --add-data "frontend;frontend" ^
  --collect-submodules uvicorn ^
  --hidden-import backend.main ^
  --hidden-import scripts.download_tiles ^
  run_app.py

echo Build complete: dist\Fireline.exe
