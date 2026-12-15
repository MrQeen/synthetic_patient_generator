@echo off
setlocal EnableExtensions

chcp 65001 >nul

rem One-click PSCI synthetic patient generator + translator (Windows)
rem Outputs strictly two clean folders under output\ (zero extra files):
rem   output\synthetic\<case>.json            (raw 5-layer DAG profile with Axis A x Axis B stratum)
rem   output\translated\<case>.translated.json (clean translated profile with mandatory Section 3.8 & patient_agenda)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

set "GEN_SCRIPT=%ROOT_DIR%\synthetic_profile_generator\synthetic.py"
set "PROFILE_SCRIPT=%ROOT_DIR%\profile_translator\tools\generate_profiles.py"
set "OUT_DIR=%ROOT_DIR%\output"

if not exist "%GEN_SCRIPT%" (
    echo [ERROR] Generator script not found: "%GEN_SCRIPT%"
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)
if not exist "%PROFILE_SCRIPT%" (
    echo [ERROR] Profile translator script not found: "%PROFILE_SCRIPT%"
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

set "PY_CMD="
where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)
if "%PY_CMD%"=="" (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo ========================================================================
    echo  [ERROR] Python 3.10+ was not found on PATH.
    echo ========================================================================
    echo  Install Python 3.10+ from https://www.python.org/ ^(check "Add Python to PATH"^)
    echo  and run:  pip install -r requirements.txt
    echo ========================================================================
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

%PY_CMD% -c "import yaml" >nul 2>&1
if errorlevel 1 (
    echo ========================================================================
    echo  [ERROR] Missing dependency: PyYAML is not installed.
    echo ========================================================================
    echo  Run this command in the repository root:
    echo    %PY_CMD% -m pip install -r requirements.txt
    echo ========================================================================
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

pushd "%ROOT_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to enter repository root: "%ROOT_DIR%"
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b 1
)

if "%~1"=="" (
    %PY_CMD% -B -c "import sys; sys.path.insert(0, r'%ROOT_DIR%\profile_translator'); import translate as t; cfg = t.load_config(); _, _, k = t.resolve_llm_config(cfg); sys.exit(0 if k else 2)" >nul 2>&1
    if errorlevel 2 (
        popd
        goto :missing_key
    )
    %PY_CMD% -B -u "%PROFILE_SCRIPT%" --persona-mode llm --agenda-mode llm --out-dir "%OUT_DIR%"
) else (
    %PY_CMD% -B -u "%PROFILE_SCRIPT%" %*
)
set "RUN_EXIT=%ERRORLEVEL%"
popd

echo.
if not "%RUN_EXIT%"=="0" (
    echo [ERROR] Profile generation exited with code %RUN_EXIT%.
    if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
    exit /b %RUN_EXIT%
)

if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
exit /b 0

:missing_key
echo ========================================================================
echo  [ERROR] OPENAI_API_KEY is not configured.
echo ========================================================================
echo  Set your API key using ONE of these two methods:
echo.
echo    1. Create a .env file in this folder:
echo         %ROOT_DIR%\.env
echo       containing:
echo         OPENAI_API_KEY=your_openai_api_key_here
echo       ^(or OPENROUTER_API_KEY=your_openrouter_key_here^)
echo.
echo    2. Or set OPENAI_API_KEY in your terminal environment before running.
echo ========================================================================
echo.
if "%~1"=="" if not "%NO_PAUSE%"=="1" pause
exit /b 2
