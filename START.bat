@echo off
title DeepFusionNet AI Detector
echo.
echo ============================================
echo   DeepFusionNet AI Image Detector
echo ============================================
echo.

REM Check if venv exists
if exist ".venv\Scripts\python.exe" (
    echo [OK] Virtual environment found.
    .venv\Scripts\python.exe run.py
    goto :end
)

REM Check if dependencies are installed globally
python -c "import torch, fastapi, uvicorn" 2>nul
if %errorlevel%==0 (
    echo [OK] Dependencies found in system Python.
    python run.py
    goto :end
)

REM First run - create venv and install
echo [SETUP] First run detected. Creating virtual environment...
python -m venv .venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create venv. Make sure Python 3.10+ is installed.
    pause
    goto :end
)
echo [SETUP] Installing dependencies (this may take a few minutes)...
.venv\Scripts\pip.exe install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    goto :end
)
echo [OK] Setup complete!
echo.
.venv\Scripts\python.exe run.py

:end
pause
