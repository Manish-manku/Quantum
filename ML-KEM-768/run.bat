@echo off
setlocal
cd /d "%~dp0"

set "PYCMD="
python --version >nul 2>nul && set "PYCMD=python"
if not defined PYCMD (
    py -3 --version >nul 2>nul && set "PYCMD=py -3"
)
if not defined PYCMD (
    echo [ERROR] Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/
    echo         and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    %PYCMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment.
        pause
        exit /b 1
    )
)

set "VPY=.venv\Scripts\python.exe"

"%VPY%" -c "import pqcrypto.kem.ml_kem_768" >nul 2>nul && goto run
"%VPY%" -c "import kyber_py.ml_kem" >nul 2>nul && goto run

echo Installing required packages. This is needed only the first time...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt
"%VPY%" -c "import pqcrypto.kem.ml_kem_768" >nul 2>nul && goto run

echo pqcrypto could not be installed or loaded. Installing the kyber-py ML-KEM library instead...
"%VPY%" -m pip install "kyber-py>=1.0.0"
"%VPY%" -c "import kyber_py.ml_kem" >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)

:run
"%VPY%" main.py
if errorlevel 1 (
    pause
    exit /b 1
)
endlocal
