@echo off
REM Starts the ECHO API (port 8000) and the React app (port 5173).
REM Close both windows to stop.
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo Python environment not found. In this folder run:
  echo   python -m venv .venv
  echo   .venv\Scripts\activate
  echo   pip install -r requirements.txt
  pause
  exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo Node.js is not installed. Install the LTS version from https://nodejs.org and run this again.
  pause
  exit /b 1
)

start "ECHO API" cmd /k ".venv\Scripts\activate && python -m uvicorn api.server:app --port 8000"

cd frontend
if not exist node_modules (
  echo Installing frontend packages, first run only...
  call npm install
)
start "" cmd /c "timeout /t 5 >nul && start http://localhost:5173"
npm run dev
