@echo off
chcp 65001 >nul 2>&1
echo ============================================================
echo   GateMate - Objective Flow Cytometry Gating
echo   Streamlit GUI
echo ============================================================
echo.
echo Starting Web UI...
echo Open http://localhost:8501 in your browser after the server starts.
echo Press Ctrl+C to stop the server.
echo.

python -m streamlit run "%~dp0app.py" --server.port 8501 --server.headless true

pause
