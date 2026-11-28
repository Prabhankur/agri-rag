@echo off
setlocal
cd /d "%~dp0.."

REM ---- local RAG build (resumable) -------------------------------------------
set "PY=%CD%\.python312\python.exe"
if not exist "%PY%" (
  echo ERROR: %PY% not found.
  exit /b 1
)

set EMBEDDING__DEVICE=cuda
set EMBEDDING__BATCH_SIZE=16
set EMBEDDING__MAX_SEQ_LENGTH=512
set TOKENIZERS_PARALLELISM=false

echo === embed phase (resumes from last checkpoint) ===
"%PY%" -u scripts\local_rag_embed.py --phase embed --model "%CD%\.models\bge-m3" --device cuda --batch-size 16 --chunk 2048
if errorlevel 1 (
  echo.
  echo Embed phase failed. Re-run this file to resume from the last checkpoint.
  exit /b 1
)

echo.
echo === finalize phase (build FAISS HNSW + BM25) ===
"%PY%" -u scripts\local_rag_embed.py --phase finalize --model "%CD%\.models\bge-m3" --device cuda
if errorlevel 1 exit /b 1

echo.
echo === DONE ===
type indexes\local\manifest.json
echo.
echo Query it with:
echo   .python312\python.exe scripts\local_rag_chat.py "your question"
endlocal
