@echo off
echo ============================================
echo Starting Loque Fashion Detection Backend
echo ============================================
echo.

cd /d "%~dp0"

REM Check if .env exists
if not exist .env (
    echo WARNING: .env file not found!
    echo Please create .env with your DEEPSEEK_API_KEY
    echo.
    pause
)

REM Activate conda/venv if needed
REM call conda activate your_env_name

echo Installing/Checking dependencies...
pip install -r requirements.txt --quiet

echo.
echo Starting FastAPI server on http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.
echo Press Ctrl+C to stop the server
echo.

python backend/api.py

pause

