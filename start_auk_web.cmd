@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "HF_HUB_OFFLINE=1"
set "NO_PROXY=localhost,127.0.0.1,%NO_PROXY%"
set "PYTHONPATH=%CD%\runtime\auk-web-pkgs;%CD%\runtime\auk-pkgs;%CD%\vendor\AuK\src"
".venv\Scripts\python.exe" -u -m auk.infer.infer_gradio --base_ckpt "models\AuK\auk_base.safetensors" --base_config "models\AuK\config.yaml" --qwen_path "models\Qwen2.5-Omni-3B" --cpu_offload --host 127.0.0.1 --port 7860
if errorlevel 1 pause
