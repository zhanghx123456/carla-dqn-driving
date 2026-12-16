@echo off
cd /d "%~dp0project" || exit /b 1
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
set "LAB_PY=python"
if exist "%~dp0Python\python.exe" set "LAB_PY=%~dp0Python\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "LAB_PY=%~dp0.venv\Scripts\python.exe"
if not defined CARLA_SIM_PATH set "CARLA_SIM_PATH=%~dp0WindowsNoEditor\CarlaUE4.exe"
for %%I in ("%CARLA_SIM_PATH%") do set "PYTHONPATH=%%~dpIPythonAPI\carla"
"%LAB_PY%" -m tensorboard.main --host 127.0.0.1 --port 6006 --logdir .\speed_v2\events
if errorlevel 1 pause

