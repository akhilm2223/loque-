@echo off
echo ========================================
echo   LOQUE AI - Multi-View Generation
echo ========================================
echo.
echo Starting Backend (Vertex AI Imagen)...
echo.

start cmd /k "cd /d %~dp0 && .venv\Scripts\activate && python backend/api.py"

timeout /t 5 /nobreak >nul

echo Backend started! Now starting Frontend...
echo.

start cmd /k "cd /d %~dp0\frontend && npm run dev"

echo.
echo ========================================
echo   LOQUE AI IS NOW RUNNING!
echo ========================================
echo.
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:5173
echo.
echo Upload an image to generate 7 views!
echo.
pause

