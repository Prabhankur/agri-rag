@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0.."

echo === Agri-RAG local vector DB setup ===

where python >nul 2>&1
if errorlevel 1 (
  echo ERROR: python not found on PATH.
  echo   Install Python 3.11/3.12, or fix Windows Store aliases:
  echo     Settings ^> Apps ^> Advanced app settings ^> App execution aliases
  echo   Then reopen the terminal.
  exit /b 1
)

python -c "import sys; print('python', sys.version.split()[0])"
if errorlevel 1 exit /b 1

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment .venv ...
  python -m venv .venv || exit /b 1
)

call ".venv\Scripts\activate.bat" || exit /b 1
python -m pip install --upgrade pip wheel setuptools || exit /b 1
python -m pip install -r requirements.txt || exit /b 1

if not exist ".env" (
  echo Note: no .env found. Defaults are used ^(no database is needed for the local index^).
)

echo.
echo === smoke test: build an index from 3 documents ===
python scripts\local_rag_build.py --data data\raw\icar --limit-files 3 || exit /b 1

echo.
echo === setup complete ===
echo Full build (all collections^):
echo   python scripts\local_rag_build.py --data data\raw\icar
echo Ask a question:
echo   python scripts\local_rag_chat.py "how to control stem borer in rice"
endlocal
