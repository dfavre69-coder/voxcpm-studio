@echo off
REM Copyright 2026 Denis Favre - SPDX-License-Identifier: Apache-2.0
REM Lance VoxCPM2 Voice Studio avec son environnement Python.
cd /d "%~dp0"
if not exist "%~dp0voxcpm_env\Scripts\python.exe" (
    echo.
    echo   L'environnement n'est pas installe : lance d'abord installer.bat
    echo.
    pause
    exit /b 1
)
set "TQDM_DISABLE=1"
"%~dp0voxcpm_env\Scripts\python.exe" "%~dp0voxcpm_studio.py"
if errorlevel 1 pause
