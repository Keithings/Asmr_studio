@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%PROJECT_ROOT%runtime\index-pkgs;%PROJECT_ROOT%runtime\auk-web-pkgs"
set "HF_HUB_OFFLINE=1"
set "NO_PROXY=localhost,127.0.0.1,%NO_PROXY%"
cd /d "%PROJECT_ROOT%vendor\indextts2-studio"
"%PROJECT_ROOT%.venv\Scripts\python.exe" -u server.py --host 127.0.0.1 --port 7861 --model_dir checkpoints
if errorlevel 1 pause
