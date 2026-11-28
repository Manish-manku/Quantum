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

"%VPY%" -c "import pennylane, numpy, sklearn, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo Installing required packages. This is needed only the first time...
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

"%VPY%" main.py
if errorlevel 1 (
    pause
    exit /b 1
)
endlocal
