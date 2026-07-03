@echo off
echo ====================================================
echo         LAMA Backend Server
echo ====================================================
echo.
echo Starting server on http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo Press Ctrl+C to stop.
echo.
python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
pause
