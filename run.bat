@echo off
title Flower Recognition
color 0E

echo ============================================================
echo           Flower Recognition - Quick Run
echo ============================================================
echo.

cd /d "%~dp0"

py --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found
    pause
    exit /b 1
)

py run.py %*

pause
