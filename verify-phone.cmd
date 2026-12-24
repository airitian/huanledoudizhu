@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PATH=%PATH%;C:\Program Files\Oppo Connect\daemon\bin"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
".venv\Scripts\python.exe" -m scripts.verify_env --frames 100
set "result=%errorlevel%"
if not defined DDZ_BATCH pause
exit /b %result%
