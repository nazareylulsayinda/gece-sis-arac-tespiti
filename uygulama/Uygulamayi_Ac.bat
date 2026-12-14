@echo off
chcp 65001 >nul
title Gece ve Sisli Havada Arac Tespiti
cd /d "%~dp0"
set GRADIO_ANALYTICS_ENABLED=False
set YOLO_OFFLINE=True
echo Uygulama aciliyor, tarayici birazdan kendiliginden acilacak...
echo Kapatmak icin bu pencereyi kapat.
".venv\Scripts\python.exe" uygulama.py
pause
