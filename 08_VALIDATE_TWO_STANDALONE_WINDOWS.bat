@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
set "REFERENCE=%~dp0..\runs\REPAIRED_FIVE_SEEDS_20261107"
set "DATA=%~dp0..\local_data"
set "ADDITIONAL=%~dp0..\runs\ADDITIONAL_TWO_STANDALONE_20261215"
echo Validating 1910 new records and recomputing full 10-model summary (no training).
"%PY%" "%~dp0code\validate_and_analyze_two.py" --reference "%REFERENCE%" --additional "%ADDITIONAL%" --data-root "%DATA%"
if errorlevel 1 (
  echo VALIDATION FAILED. Do NOT upload results as final.
  pause
  exit /b 1
)
echo 10-model analysis and validation completed successfully.
pause
