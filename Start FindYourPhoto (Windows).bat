@echo off
setlocal EnableExtensions
title FindYourPhoto
cd /d "%~dp0"
if exist ".runtime\app" (
    attrib +h ".runtime" >nul 2>&1
    cd /d ".runtime"
)

echo =========================================
echo   FindYourPhoto
echo =========================================
echo.

set "VENV_PY=.venv\Scripts\python.exe"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import gradio, torch, transformers" >nul 2>&1
    if not errorlevel 1 goto :launch
)

echo First-time setup: preparing FindYourPhoto on this PC.
echo This takes a few minutes once. Future launches will open in seconds.
echo.

set "PY_CMD="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"

if not defined PY_CMD (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)

if defined PY_CMD goto :setup_with_python

echo Python 3.10+ was not found. Installing a private Python automatically via uv...
set "UV_BIN="
where uv >nul 2>&1
if not errorlevel 1 set "UV_BIN=uv"
if not defined UV_BIN if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_BIN if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.cargo\bin\uv.exe"

if not defined UV_BIN (
    powershell -ExecutionPolicy Bypass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"
    if not defined UV_BIN if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.cargo\bin\uv.exe"
)

if not defined UV_BIN (
    echo.
    echo Automatic Python download failed.
    echo Please install Python 3.12 from https://www.python.org/downloads/windows/
    echo (check "Add python.exe to PATH"), then double-click this file again.
    goto :fail
)

"%UV_BIN%" venv --python 3.12 .venv
if errorlevel 1 goto :fail

echo Installing photo search libraries...
"%UV_BIN%" pip install --python "%VENV_PY%" torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
"%UV_BIN%" pip install --python "%VENV_PY%" -r app\requirements.txt
if errorlevel 1 goto :fail
"%UV_BIN%" pip install --python "%VENV_PY%" pillow-heif >nul 2>&1
goto :launch

:setup_with_python
echo Using %PY_CMD%
if not exist "%VENV_PY%" (
    %PY_CMD% -m venv .venv
    if errorlevel 1 goto :fail
)
"%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
echo Installing photo search libraries...
"%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
"%VENV_PY%" -m pip install -r app\requirements.txt
if errorlevel 1 goto :fail
"%VENV_PY%" -m pip install pillow-heif >nul 2>&1

:launch
echo.
"%VENV_PY%" -m app.launcher
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo FindYourPhoto could not finish starting. Check the message above for details.
pause
exit /b 1
