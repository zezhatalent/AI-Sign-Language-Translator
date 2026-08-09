@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first.
    pause
    exit /b 1
)

if not exist "models\gesture_model.tflite" if not exist "models\gesture_model.keras" (
    echo.
    echo [WARNING] No trained model found. Create a demo model with:
    echo     .venv\Scripts\python server\scripts\train_model.py --synthetic
    echo.
)

echo Starting backend  : http://localhost:8000   (API docs /docs)
start "Sign Translator - Backend" cmd /k ".venv\Scripts\activate.bat && uvicorn server.app.main:app --host 0.0.0.0 --port 8000"

echo Starting frontend : http://localhost:5173
start "Sign Translator - Frontend" cmd /k "cd /d frontend && npm run dev"

echo.
echo Dashboard: http://localhost:5173
echo API docs : http://localhost:8000/docs
echo Close the two console windows to stop the app.
pause
