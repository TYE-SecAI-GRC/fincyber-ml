@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==== FULL run (5 seeds, can take many hours). Keep this window open. ====
python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ was not found. Install Python 3.11 from python.org and tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
python --version
echo Installing required packages (first time only, a few minutes)...
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Send a screenshot of this window.
  pause
  exit /b 1
)
python run_all.py
echo.
echo Finished (or stopped with an error above). Send the results folder, or a screenshot if there is an error.
pause
