@echo off
cd /d "%~dp0project" || exit /b 1
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
"%LAB_PY%" -u launch.py trial
if errorlevel 1 pause
