@echo off
setlocal EnableExtensions
title YouTube Video to Text
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "NEED_SETUP=0"

if not exist "%VENV_PY%" (
    set "NEED_SETUP=1"
) else (
    "%VENV_PY%" -c "import fastapi, uvicorn, yt_dlp, faster_whisper, imageio_ffmpeg" >nul 2>&1
    if errorlevel 1 (
        echo [YouTube Video to Text] Incomplete setup detected. Resuming installation...
        set "NEED_SETUP=1"
    )
)

if "%NEED_SETUP%"=="1" (
    echo ============================================================
    echo   YouTube Video to Text - First-Time Setup
    echo   This only runs once. Next launches will open immediately.
    echo ============================================================
    echo.

    set "SYS_PY="
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "SYS_PY=py -3"
    ) else (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if not errorlevel 1 (
            set "SYS_PY=python"
        )
    )

    if not defined SYS_PY (
        echo [ERROR] Python 3.10 or newer was not found on this PC.
        echo.
        echo How to fix:
        echo   1. Download Python 3.11 or 3.12 from https://www.python.org/downloads/
        echo   2. Check "Add Python to PATH" during installation.
        echo   3. Run run.bat again.
        echo.
        pause
        exit /b 1
    )

    if not exist "%VENV_PY%" (
        echo [1/3] Creating isolated Python environment ^(.venv^)...
        %SYS_PY% -m venv "%~dp0.venv"
        if errorlevel 1 (
            echo.
            echo [ERROR] Could not create .venv folder.
            echo Make sure you have write permission in this folder and enough free disk space.
            echo.
            pause
            exit /b 1
        )
    ) else (
        echo [1/3] Existing .venv found, reusing it...
    )

    echo [2/3] Installing core packages ^(~150 MB, please wait^)...
    "%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
    "%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install core packages.
        echo Check your internet connection or firewall/antivirus settings, then run run.bat again.
        echo.
        pause
        exit /b 1
    )

    echo [3/3] Checking NVIDIA GPU and CUDA 12 libraries...
    nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        "%VENV_PY%" -c "import ctypes; ctypes.WinDLL('cublas64_12.dll'); ctypes.WinDLL('cudnn_ops64_9.dll')" >nul 2>&1
        if errorlevel 1 (
            echo NVIDIA GPU detected. Installing CUDA 12 runtime ^(~800 MB, one-time^)...
            "%VENV_PY%" -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
            if errorlevel 1 (
                echo.
                echo [WARNING] Could not install CUDA 12 libraries. The app will still work in CPU mode.
                echo.
            )
        ) else (
            echo System CUDA 12 libraries found. Skipping GPU runtime download.
        )
    ) else (
        echo No NVIDIA GPU detected. Running in CPU mode ^(no extra download needed^).
    )

    echo.
    echo ============================================================
    echo   Setup complete! Starting YouTube Video to Text...
    echo ============================================================
    echo.
)

"%VENV_PY%" "%~dp0gui.py"
if errorlevel 1 (
    echo.
    echo [ERROR] YouTube Video to Text stopped with an error ^(see details above^).
    echo If this persists, delete the .venv folder and run run.bat again.
    echo.
    pause
)
