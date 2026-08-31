@echo off
rem ============================================================================
rem SIH26174 - Training pipeline entry point (Windows, Command Prompt/PowerShell)
rem ============================================================================
rem Usage:
rem   train_windows.bat                  run all implemented stages
rem   train_windows.bat --with-generate  generate dataset first, then train
rem   train_windows.bat --dry-run        print what would run
rem
rem Environment variables (all optional):
rem   DATASET          dataset root dir      (default: data\dataset)
rem   DATASET_VERSION  dataset version       (default: v1)
rem   DEVICE           auto|cuda|cpu         (default: auto)
rem   SKIP_STAGES      comma list, e.g. 3,4
rem
rem Stages (same as train_linux.sh):
rem   1 dataset validation        (Phase 1 - implemented)
rem   2 format export (YOLO/COCO) (Phase 1 - implemented)
rem   3 detector fine-tune        (Phase 2 - pending)
rem   4 pose fine-tune            (Phase 2 - pending)
rem   5 HAR training              (Phase 3 - pending)
rem   6 temporal refinement       (Phase 3 - pending)
rem   7 deployment export         (Phase 5 - pending)
rem
rem Exit codes: 0 all stages complete, 1 stage failed, 3 pipeline incomplete.
rem ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "REPO=%cd%"

set "WITH_GENERATE=0"
set "DRY_RUN=0"
for %%a in (%*) do (
  if "%%a"=="--with-generate" set "WITH_GENERATE=1"
  if "%%a"=="--dry-run" set "DRY_RUN=1"
)

if "%DATASET%"=="" set "DATASET=data\dataset"
if "%DATASET_VERSION%"=="" set "DATASET_VERSION=v1"
if "%DEVICE%"=="" set "DEVICE=auto"
set "DATASET_DIR=%REPO%\%DATASET%\%DATASET_VERSION%"

for /f "tokens=2 delims==" %%a in ('wmic os get localdatetime /value') do set "DT=%%a"
set "TS=!DT:~0,8!_!DT:~8,6!"
if not exist "%REPO%\logs" mkdir "%REPO%\logs"
for /d %%d in (detector pose har fusion deployment) do if not exist "%REPO%\runs\%%d" mkdir "%REPO%\runs\%%d"
set "SUMMARY=%REPO%\logs\train_%TS%_summary.log"

echo [train] ============================================================ >> "%SUMMARY%"
echo [train]  SIH26174 training pipeline - Windows >> "%SUMMARY%"
echo [train] ============================================================

rem --- 1. python check -------------------------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
  echo [train] FAIL: python not found on PATH
  exit /b 1
)
for /f "tokens=2" %%v in ('python --version 2^>^&1') do set "PYVER=%%v"
echo [train] python: %PYVER%

if "%DRY_RUN%"=="0" (
  echo [train] installing dependencies (requirements.txt + requirements-train.txt)...
  python -m pip install --quiet -r requirements.txt
  python -m pip install --quiet -r requirements-train.txt
)

rem --- 2. GPU detection ---------------------------------------------------------------
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >nul 2>nul
if %errorlevel%==0 (
  for /f "delims=" %%g in ('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader') do echo [train] GPU: %%g
) else (
  echo [train] GPU: none detected (CPU-only run - expect long training times)
)
echo [train] device: %DEVICE%

rem --- 3. config + dataset --------------------------------------------------------------
for %%f in (config\experiment.yaml config\config.yaml config\dataset.yaml) do (
  if not exist "%REPO%\%%f" (
    echo [train] FAIL: missing %%f
    exit /b 1
  )
)
if "%WITH_GENERATE%"=="1" (
  echo [train] generating dataset -^> %DATASET_DIR%
  if "%DRY_RUN%"=="0" python scripts\generate_dataset.py --config config\dataset.yaml --out "%DATASET_DIR%"
)
if not exist "%DATASET_DIR%\manifest.json" (
  echo [train] FAIL: dataset manifest not found at %DATASET_DIR%\manifest.json
  echo [train]       generate it first:  python scripts\generate_dataset.py
  exit /b 1
)
echo [train] dataset: %DATASET_DIR%

rem --- 4. reproducibility record ----------------------------------------------------------
for /f "tokens=*" %%c in ('git rev-parse HEAD 2^>nul') do set "GIT_COMMIT=%%c"
if "%GIT_COMMIT%"=="" set "GIT_COMMIT=unknown"
(
  echo timestamp_utc: %DATE% %TIME%
  echo git_commit: %GIT_COMMIT%
  echo dataset: %DATASET_DIR%
  echo device: %DEVICE%
  echo python: %PYVER%
) > "%REPO%\runs\train_%TS%_repro.txt"

set "INCOMPLETE=0"

rem --- 5. stages ---------------------------------------------------------------------------
call :run_stage 1 "dataset validation" validate_dataset --dataset "%DATASET_DIR%" --report-json "%DATASET_DIR%\validation_report.json"
if errorlevel 1 exit /b 1
call :run_stage 2 "format export" export_coco --dataset "%DATASET_DIR%"
if errorlevel 1 exit /b 1
call :run_stage 3 "detector fine-tune" train_detector
if errorlevel 1 exit /b 1
call :run_stage 4 "pose fine-tune" train_pose
if errorlevel 1 exit /b 1
call :run_stage 5 "har training" train_har
if errorlevel 1 exit /b 1
call :run_stage 6 "temporal refinement" train_fusion
if errorlevel 1 exit /b 1
call :run_stage 7 "deployment export" export_models
if errorlevel 1 exit /b 1

rem --- 6. summary -----------------------------------------------------------------------------
if "%INCOMPLETE%"=="1" (
  echo [train] RESULT: INCOMPLETE - implemented stages passed; remaining phases not yet implemented.
  echo [train] summary: %SUMMARY%
  exit /b 3
)
echo [train] RESULT: SUCCESS - all stages complete.
echo [train] summary: %SUMMARY%
exit /b 0

rem ============================================================================
rem run_stage <no> <name> <runner> [args...]
rem ============================================================================
:run_stage
set "NO=%~1"
set "NAME=%~2"
set "RUNNER=%~3"
shift /3
echo ,%SKIP_STAGES:~1%, | findstr /C:",%NO%," >nul 2>nul && (
  echo [train] SKIP stage %NO% (%NAME%)
  goto :eof
)
if not exist "%REPO%\scripts\%RUNNER%.py" (
  echo [train] SKIP stage %NO% (%NAME%) - runner scripts\%RUNNER%.py not implemented yet (see phase docs)
  set "INCOMPLETE=1"
  goto :eof
)
echo [train] stage %NO%: %NAME%
set "LOGF=%REPO%\logs\train_%TS%_%NO%_%NAME: =_%.log"
if "%DRY_RUN%"=="1" (
  echo [train]   (dry-run) python scripts\%RUNNER%.py %*
  goto :eof
)
python "%REPO%\scripts\%RUNNER%.py" %* > "%LOGF%" 2>&1
if errorlevel 1 (
  echo [train] STAGE %NO% FAILED - last 40 log lines:
  more +0 "%LOGF%" 2>nul | findstr /n "^" | findstr /b "50[0-9]\?:" 2>nul
  echo [train] full log: %LOGF%
  exit /b 1
)
echo [train]   done -^> %LOGF%
goto :eof
