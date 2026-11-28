@echo off
setlocal
cd /d "%~dp0.."

REM ---- Agri-RAG web UI (local index, no Postgres needed) ----------------------
REM Usage:  scripts\run_ui.bat            -> http://127.0.0.1:8080
REM         scripts\run_ui.bat --port 9000 --device cpu

set "PY=%CD%\.python312\python.exe"
if not exist "%PY%" (
  if exist "%CD%\.venv\Scripts\python.exe" (
    set "PY=%CD%\.venv\Scripts\python.exe"
  ) else (
    set "PY=python"
  )
)

if not exist "indexes\local\manifest.json" (
  echo ERROR: no local index found. Build it first:
  echo   scripts\build_local_vector_db.bat
  exit /b 1
)

set TOKENIZERS_PARALLELISM=false
echo Starting Agri-RAG UI ... your browser will open automatically.
"%PY%" -u scripts\local_rag_server.py --open %*
endlocal
