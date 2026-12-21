@echo off
cd /d "%~dp0"

echo ========================================
echo   SignBridge - Starting...
echo ========================================
echo.

REM --- 1. Check that Python 3.11 is available ---
set "PY_CMD="

py -3.11 --version >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3.11"
    goto :found_python
)

python --version 2>&1 | findstr /R /C:"Python 3\.11\." >nul
if %errorlevel%==0 (
    set "PY_CMD=python"
    goto :found_python
)

echo [ERROR] Python 3.11 was not found on this computer.
echo Please install Python 3.11 from https://www.python.org/downloads/
echo During installation, make sure to tick "Add Python to PATH".
echo.
pause
exit /b 1

:found_python
echo Using: %PY_CMD%

REM --- 2. Create .venv_app if it does not exist ---
if not exist ".venv_app\Scripts\python.exe" (
    echo Creating virtual environment ^(.venv_app^)...
    %PY_CMD% -m venv ".venv_app"
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to create the virtual environment.
        pause
        exit /b 1
    )
)

REM --- 3. Install requirements on the first run only ---
if not exist ".venv_app\installed.flag" (
    echo.
    echo First-time setup: installing required packages.
    echo This may take several minutes and needs an internet connection...
    echo.
    ".venv_app\Scripts\python.exe" -m pip install --upgrade pip
    ".venv_app\Scripts\python.exe" -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo.
        echo [ERROR] Package installation failed.
        echo Please check your internet connection and try again.
        pause
        exit /b 1
    )
    echo installed> ".venv_app\installed.flag"
    echo.
    echo Setup complete!
)

REM --- 4. Run SignBridge ---
echo.
echo Launching SignBridge...
".venv_app\Scripts\python.exe" "main.py"
if errorlevel 1 (
    echo.
    echo [ERROR] SignBridge crashed or exited with an error.
    pause
    exit /b 1
)

exit /b 0
