@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B baslat.py
) else (
  python -B baslat.py
)
if errorlevel 1 pause
