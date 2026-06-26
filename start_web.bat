@echo off
title Flower Recognition - Web Version
color 0B

echo ============================================================
echo           Flower Recognition - Web Version
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/3] Checking Python...
py --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found
    pause
    exit /b 1
)
echo       Python OK

echo.
echo [2/3] Installing Flask...
py -m pip install flask -q

echo.
echo [3/3] Starting web server...
echo.
echo ============================================================
echo  Web Version Instructions:
echo  1. Browser will open automatically
echo  2. Or visit: http://127.0.0.1:5000
echo  3. Upload flower image and click "Recognize"
echo  4. Press Ctrl+C to stop server
echo ============================================================
echo.

py app.py

pause
