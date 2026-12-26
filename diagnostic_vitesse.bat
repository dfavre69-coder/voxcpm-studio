@echo off
REM Copyright 2026 Denis Favre - SPDX-License-Identifier: Apache-2.0
REM Mesure la vitesse de VoxCPM2 selon les reglages (studio ferme).
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0voxcpm_env\Scripts\python.exe" (
    echo   L'environnement n'est pas installe : lance d'abord installer.bat
    pause
    exit /b 1
)
echo.
echo   Diagnostic de vitesse de VoxCPM2 (10 a 20 minutes).
echo   Fermez le studio, ComfyUI et Ollama pour une mesure fiable.
echo.
set "VOIX="
set "TRANS="
set /p "VOIX=  Extrait WAV de votre voix (glisser le fichier ici, Entree = aucun) : "
if defined VOIX set "VOIX=%VOIX:"=%"
if defined VOIX set /p "TRANS=  Transcription exacte de cet extrait (Entree = aucune) : "
set "TQDM_DISABLE=1"
if defined VOIX (
  "%~dp0voxcpm_env\Scripts\python.exe" "%~dp0diagnostic_vitesse.py" --voix "%VOIX%" --transcription "%TRANS%"
) else (
  "%~dp0voxcpm_env\Scripts\python.exe" "%~dp0diagnostic_vitesse.py"
)
echo.
pause
