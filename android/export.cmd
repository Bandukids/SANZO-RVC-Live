@echo off
setlocal
cd /d "%~dp0.."
if not defined SANZO_PYTHON set "SANZO_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%SANZO_PYTHON%" set "SANZO_PYTHON=python"
"%SANZO_PYTHON%" -X utf8 -B android\export_android.py --choose
if errorlevel 1 pause
