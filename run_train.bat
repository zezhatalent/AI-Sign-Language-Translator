@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Training the gesture classifier...
python server\scripts\train_model.py %*
echo.
echo Done. Restart start.bat if the server is already running (the new model
echo is loaded on server startup).
pause
