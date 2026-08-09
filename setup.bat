@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

echo ============================================================
echo   Edge-AI Sign Language Translator - Setup
echo ============================================================
echo.

REM ---------- 1. Python virtual environment ----------
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 goto :error
) else (
    echo [1/4] Virtual environment already exists.
)

REM ---------- 2. Python dependencies ----------
echo [2/4] Installing Python dependencies (this can take a few minutes)...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto :error

REM ---------- 3. Frontend dependencies ----------
echo [3/4] Installing frontend dependencies...
pushd "%ROOT%frontend"
if not exist "node_modules" (
    call npm install
    if errorlevel 1 goto :error
) else (
    echo       node_modules already present.
)
popd

REM ---------- 4. MediaPipe browser model ----------
echo [4/4] Downloading MediaPipe hand-landmarker model for the browser...
if not exist "frontend\public\models\hand_landmarker.task" (
    curl -L -o "frontend\public\models\hand_landmarker.task" ^
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    if errorlevel 1 (
        echo       WARNING: download failed - the app will fall back to the CDN copy.
    )
) else (
    echo       model already present.
)

echo.
echo ============================================================
echo   Setup complete!
echo.
echo   Next steps:
echo     1. Collect data :  .venv\Scripts\python server\scripts\collect_data.py
echo     2. Train model  :  .venv\Scripts\python server\scripts\train_model.py
echo        (no webcam?  add --synthetic)
echo     3. Run the app  :  start.bat
echo ============================================================
pause
exit /b 0

:error
echo.
echo *** Setup failed. See the messages above. ***
pause
exit /b 1
