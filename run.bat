@echo off
setlocal enabledelayedexpansion

:: ---------------------------------------------------------------------------
:: Flipkart Gridlock — Full From-Scratch Pipeline
:: ---------------------------------------------------------------------------

cd /d "%~dp0"

:: ── Step 1: Sterilize workspace via Python (reliable cross-platform) ─────────
echo [1/6] Cleaning workspace...
python cleanup.py
if errorlevel 1 (
    echo ERROR: cleanup failed.
    exit /b 1
)
echo       OK

:: ── Step 2: Virtual environment ──────────────────────────────────────────────
echo [2/6] Setting up virtual environment...
if not exist venv (
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Cannot create venv. Ensure Python 3.9+ is on PATH.
        exit /b 1
    )
)
call venv\Scripts\activate.bat
echo       OK

:: ── Step 3: Dependencies ─────────────────────────────────────────────────────
echo [3/6] Installing dependencies...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed.
    exit /b 1
)
echo       OK

:: ── Step 4: Feature engineering (from raw CSVs) ──────────────────────────────
echo [4/6] Building features from raw data...
python feature_engineering.py
if errorlevel 1 (
    echo ERROR: feature_engineering.py failed.
    exit /b 1
)
echo       OK

:: ── Step 5: Train ensemble + generate submission ─────────────────────────────
echo [5/6] Training ensemble and generating submission...
python train_pipeline.py
if errorlevel 1 (
    echo ERROR: train_pipeline.py failed.
    exit /b 1
)
echo       OK

:: ── Step 6: Package source code ──────────────────────────────────────────────
echo [6/6] Packaging source code...
powershell -NoProfile -Command "Compress-Archive -Force -Path 'feature_engineering.py','train_pipeline.py','requirements.txt','run.bat','cleanup.py','README.md' -DestinationPath 'submission_code.zip'" 2>nul
if exist submission_code.zip (echo       OK) else (echo       SKIP: zip manually)

:: ── Done ─────────────────────────────────────────────────────────────────────
echo.
echo  Outputs:
echo    FINAL_SUBMISSION.csv   -- upload to leaderboard
echo    submission_code.zip    -- source code archive
echo    pipeline.log           -- training log
echo.
pause
