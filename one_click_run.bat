@echo off
title Flower Recognition System
color 0A

echo ============================================================
echo           Flower Recognition System - One Click Run
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/4] Checking Python...
py --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found, please install Python 3.8+
    pause
    exit /b 1
)
echo       Python OK

echo.
echo [2/4] Installing dependencies...
py -m pip install torch torchvision numpy matplotlib Pillow flask -q

echo.
echo [3/4] Checking dataset...
if not exist "flower_photos" (
    echo Error: flower_photos folder not found
    pause
    exit /b 1
)
echo       Dataset OK

echo.
echo [4/4] Starting training...
echo.
echo ============================================================
echo  Training Info:
echo  - Two-stage training strategy
echo  - Stage 1: Freeze backbone, train classifier (10 epochs)
echo  - Stage 2: Unfreeze all, fine-tune (20 epochs)
echo  - Time: 15-30 minutes
echo ============================================================
echo.

py run.py --train

echo.
echo ============================================================
echo  Training completed!
echo  Model: saved_models\best_model.pth
echo  Curves: outputs\training_curves_full.png
echo  Prediction: outputs\prediction_result.png
echo.
echo  Start web version:
echo  - Double click "start_web.bat"
echo  - Or run: python app.py
echo ============================================================

pause
