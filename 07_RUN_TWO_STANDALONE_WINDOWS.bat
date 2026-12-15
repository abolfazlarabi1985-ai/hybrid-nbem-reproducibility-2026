@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
set "REFERENCE=%~dp0..\runs\REPAIRED_FIVE_SEEDS_20261107"
set "DATA=%~dp0..\local_data"
set "OUTPUT=%~dp0..\runs\ADDITIONAL_TWO_STANDALONE_20261215"
echo Running two standalone models on RECORDED outer folds. Original eight-model results remain unchanged.
"%PY%" "%~dp0code\run_two_standalone.py" --reference "%REFERENCE%" --data-root "%DATA%" --output "%OUTPUT%"
if errorlevel 1 (
  echo ERROR: The run failed. Do NOT use partial results in the manuscript.
  pause
  exit /b 1
)
echo Run finished. Execute 08_VALIDATE_TWO_STANDALONE_WINDOWS.bat next.
pause
