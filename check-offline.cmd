@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PATH=%PATH%;C:\Program Files\Oppo Connect\daemon\bin"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
".venv\Scripts\python.exe" -m pytest -q --tb=short && ".venv\Scripts\python.exe" -m scripts.run_offline_eval --num-states 500 --require-engine
set "result=%errorlevel%"
if not defined DDZ_BATCH pause
exit /b %result%
