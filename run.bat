@echo off
REM ─────────────────────────────────────────────────────────────────────
REM  Padel Match Analyzer — Windows Quick-Start
REM  Usage: run.bat [input_video_path]
REM ─────────────────────────────────────────────────────────────────────

SET INPUT=%1
IF "%INPUT%"=="" SET INPUT=data\samples\input_sample_video.mp4

echo.
echo =====================================================
echo   Padel Match Analyzer
echo =====================================================
echo.

REM Create venv
IF NOT EXIST "venv\" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate
CALL venv\Scripts\activate.bat

REM Install deps
echo Installing dependencies...
pip install -q -r requirements.txt

REM Verify model
echo Verifying pretrained model...
python train.py --pretrained-only

REM Run inference
echo Running inference on: %INPUT%
python inference.py --input %INPUT% --output output\inference_output.mp4 --conf 0.4

echo.
echo =====================================================
echo   Done!
echo   Video  -^> output\inference_output.mp4
echo   JSON   -^> output\shot_predictions_*.json
echo   CSV    -^> output\shot_predictions_*.csv
echo =====================================================
echo.
pause
