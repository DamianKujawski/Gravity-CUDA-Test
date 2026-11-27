@echo off
setlocal
cd /d "%~dp0" || goto error
title Application Launcher

set "VENV_PY=.venv\Scripts\python.exe"
set "PACKAGES=numpy glfw PyOpenGL Pillow"
set "CUPY_PACKAGE=cupy-cuda13x"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

echo Checking project files...

if not exist "main.py" (
    echo ERROR: main.py not found.
    goto error
)

echo Checking virtual environment...

if not exist "%VENV_PY%" goto repair

"%VENV_PY%" --version >nul 2>&1
if errorlevel 1 goto repair

echo Virtual environment is ready.
goto check_pip

:repair
:: Find available Python installation
echo Creating or repairing virtual environment...

set "PYTHON=python"
python --version >nul 2>&1
if errorlevel 1 set "PYTHON=py"

%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed.
    goto error
)

if exist ".venv" rmdir /s /q ".venv"
if exist ".venv" goto error

%PYTHON% -m venv .venv
if errorlevel 1 goto error

:check_pip
:: Check pip availability
echo Checking pip...

"%VENV_PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo Installing pip...
    "%VENV_PY%" -m ensurepip --upgrade
    if errorlevel 1 goto error
)

:: Check and install required packages
echo Checking dependencies...

for %%P in (%PACKAGES%) do (
    "%VENV_PY%" -m pip show %%P >nul 2>&1
    if errorlevel 1 (
        echo Installing %%P...
        "%VENV_PY%" -m pip install %%P
        if errorlevel 1 goto error
    ) else (
        echo %%P is already installed.
    )
)

:: Check GPU driver
echo Checking NVIDIA GPU...

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if errorlevel 1 (
    echo ERROR: NVIDIA GPU or driver not available.
    goto error
)

echo Checking CuPy environment...

for %%P in (cupy cupy-cuda11x cupy-cuda12x) do (
    "%VENV_PY%" -m pip show %%P >nul 2>&1
    if not errorlevel 1 (
        echo Removing conflicting package: %%P
        "%VENV_PY%" -m pip uninstall -y %%P
        if errorlevel 1 goto error
    )
)

"%VENV_PY%" -m pip show %CUPY_PACKAGE% >nul 2>&1
if errorlevel 1 (
    echo Installing %CUPY_PACKAGE% with CUDA components...
    "%VENV_PY%" -m pip install "%CUPY_PACKAGE%[ctk]"
    if errorlevel 1 goto error
) else (
    echo %CUPY_PACKAGE% is already installed.
)

echo Testing CUDA runtime...

call :test_cuda

if errorlevel 1 (
    echo CUDA test failed. Attempting to repair CuPy...
    "%VENV_PY%" -m pip install "%CUPY_PACKAGE%[ctk]"
    if errorlevel 1 goto error

    call :test_cuda
    if errorlevel 1 goto error
)

echo CUDA environment is ready.

"%VENV_PY%" -m pip check
if errorlevel 1 goto error

:: Launch application
echo Starting application...
echo.

"%VENV_PY%" main.py
if errorlevel 1 goto error

exit /b 0

:test_cuda
"%VENV_PY%" -c "import cupy as cp; x=cp.arange(1000000,dtype=cp.float32); s=cp.sum(x); cp.cuda.Stream.null.synchronize(); print('GPU:',cp.cuda.runtime.getDeviceProperties(0)['name'].decode()); print('CuPy version:',cp.__version__); print('CUDA runtime:',cp.cuda.runtime.runtimeGetVersion()); print('GPU calculation result:',float(s.get()))"
exit /b %errorlevel%

:error
echo.
echo ERROR: Application startup failed.
pause
exit /b 1