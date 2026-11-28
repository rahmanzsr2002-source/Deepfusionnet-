#!/bin/bash
# DeepFusionNet AI Detector - Linux/Mac launcher
cd "$(dirname "$0")"
echo ""
echo "============================================"
echo "  DeepFusionNet AI Image Detector"
echo "============================================"
echo ""

if [ -f ".venv/bin/python" ]; then
    echo "[OK] Virtual environment found."
    .venv/bin/python run.py
elif python3 -c "import torch, fastapi, uvicorn" 2>/dev/null; then
    echo "[OK] Dependencies found."
    python3 run.py
else
    echo "[SETUP] First run. Creating virtual environment..."
    python3 -m venv .venv
    echo "[SETUP] Installing dependencies..."
    .venv/bin/pip install -r requirements.txt
    echo "[OK] Setup complete!"
    echo ""
    .venv/bin/python run.py
fi
