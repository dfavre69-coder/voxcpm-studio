@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Publication de VoxCPM2 Voice Studio sur GitHub
cd /d "%~dp0"

REM ============================================================================
REM   PUBLICATION SUR GITHUB
REM   Copyright 2026 Denis Favre - SPDX-License-Identifier: Apache-2.0
REM
REM   Envoie le contenu de ce dossier sur le depot GitHub du projet.
REM     publier_github.bat                       demande le message du commit
REM     publier_github.bat "Ajout du karaoke"    message fourni directement
REM
REM   Fonctionne dans un clone git comme dans un dossier issu d'un ZIP : le
REM   dossier est alors raccorde a l'historique GitHub, sans rien ecraser.
REM   Ce qui est exclu par .gitignore (voix, rendus, voxcpm_env, configuration
REM   personnelle avec le jeton Hugging Face) n'est jamais envoye.
REM ============================================================================

set "NOM_DEPOT=dfavre69-coder/voxcpm-studio"
set "DEPOT=https://github.com/%NOM_DEPOT%.git"
set "PAGE=https://github.com/%NOM_DEPOT%"
set "BRANCHE=main"

echo.
echo ======================================================================
echo   PUBLICATION SUR GITHUB : %PAGE%
echo ======================================================================
echo.

REM --- 1. git ------------------------------------------------------------------
where git >nul 2>&1
if not errorlevel 1 goto :git_ok
echo   [!] git est introuvable sur cet ordinateur.
choice /c ON /m "      L'installer maintenant (winget)"
if errorlevel 2 goto :err_git
winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
set "PATH=%PATH%;%ProgramFiles%\Git\cmd"
where git >nul 2>&1
if errorlevel 1 goto :err_git
:git_ok
echo   [1/5] git : present

REM --- 2. Identite des commits ------------------------------------------------
set "GIT_NOM="
set "GIT_MAIL="
for /f "delims=" %%n in ('git config user.name 2^>nul') do set "GIT_NOM=%%n"
for /f "delims=" %%m in ('git config user.email 2^>nul') do set "GIT_MAIL=%%m"
if defined GIT_NOM goto :nom_ok
set /p "GIT_NOM=      Votre nom (affiche dans l'historique) : "
if not defined GIT_NOM goto :err_identite
git config --global user.name "%GIT_NOM%"
:nom_ok
if defined GIT_MAIL goto :mail_ok
set /p "GIT_MAIL=      Votre adresse e-mail GitHub : "
if not defined GIT_MAIL goto :err_identite
git config --global user.email "%GIT_MAIL%"
:mail_ok
echo   [2/5] Auteur : %GIT_NOM% ^<%GIT_MAIL%^>

REM --- 2 bis. Depot GitHub : cree automatiquement s'il n'existe pas ------------
REM GitHub CLI (gh) cree le depot et sert aussi d'identifiant pour git push.
where gh >nul 2>&1
if not errorlevel 1 goto :gh_ok
echo   Installation de GitHub CLI (creation automatique du depot)...
winget install -e --id GitHub.cli --accept-package-agreements --accept-source-agreements --silent >nul 2>&1
set "PATH=%PATH%;%ProgramFiles%\GitHub CLI;%LOCALAPPDATA%\Programs\GitHub CLI"
where gh >nul 2>&1
if errorlevel 1 goto :sans_gh
:gh_ok
gh auth status >nul 2>&1
if not errorlevel 1 goto :gh_connecte
echo   Connexion a GitHub : copiez le code affiche, puis validez dans la page qui s'ouvre.
gh auth login --hostname github.com --web --git-protocol https
gh auth status >nul 2>&1
if errorlevel 1 goto :sans_gh
:gh_connecte
gh auth setup-git >nul 2>&1
gh repo view %NOM_DEPOT% >nul 2>&1
if not errorlevel 1 goto :depot_existe
echo   Le depot %PAGE% n'existe pas : creation...
gh repo create %NOM_DEPOT% --public --description "VoxCPM2 Voice Studio : livres audio et voix clonees en local, moteur VoxCPM2 optimise"
if errorlevel 1 goto :err_creation
echo   Depot cree : %PAGE%
goto :depot_existe

:sans_gh
REM Sans GitHub CLI : verification sans fenetre de connexion, sinon creation a la main.
set "GIT_TERMINAL_PROMPT=0"
set "GCM_INTERACTIVE=never"
set "EXISTE="
git ls-remote "%DEPOT%" >nul 2>&1 && set "EXISTE=1"
set "GIT_TERMINAL_PROMPT="
set "GCM_INTERACTIVE="
if defined EXISTE goto :depot_existe
echo   GitHub CLI indisponible : creez le depot dans la page qui s'ouvre
echo   (nom : voxcpm-studio, public, SANS README ni licence ni .gitignore), puis revenez ici.
start "" "https://github.com/new?name=voxcpm-studio&visibility=public"
pause
git ls-remote "%DEPOT%" >nul 2>&1
if errorlevel 1 goto :err_reseau
:depot_existe

REM --- 3. Depot local, raccorde a GitHub --------------------------------------
if exist ".git" goto :git_init_ok
git init -q
git symbolic-ref HEAD refs/heads/%BRANCHE%
:git_init_ok
git remote get-url origin >nul 2>&1
if errorlevel 1 git remote add origin "%DEPOT%"

REM Aucun commit local (dossier issu d'un ZIP) : on reprend l'historique de
REM GitHub, puis les fichiers du dossier sont compares a la derniere version.
git rev-parse --verify -q HEAD >nul 2>&1
if not errorlevel 1 goto :historique_ok
echo   [3/5] Raccordement a l'historique GitHub...
git ls-remote --exit-code origin refs/heads/%BRANCHE% >nul 2>&1
if errorlevel 3 goto :err_reseau
if errorlevel 2 goto :historique_ok
git fetch -q origin %BRANCHE%
if errorlevel 1 goto :err_reseau
git update-ref refs/heads/%BRANCHE% FETCH_HEAD
git symbolic-ref HEAD refs/heads/%BRANCHE%
git reset -q
:historique_ok
for /f "delims=" %%b in ('git rev-parse --abbrev-ref HEAD 2^>nul') do set "BR=%%b"
if not defined BR set "BR=%BRANCHE%"
if "%BR%"=="HEAD" set "BR=%BRANCHE%"
echo   [3/5] Depot local pret (branche %BR%)

REM --- 4. Commit -----------------------------------------------------------------
git add -A
git diff --cached --name-only | findstr /i /r /c:"voxcpm_studio_config\.json" /c:"^voix/" /c:"^voxcpm_env/" >nul
if not errorlevel 1 goto :err_prive
git diff --cached --quiet
if not errorlevel 1 goto :rien_a_publier

echo.
echo   Modifications a publier :
echo   ----------------------------------------------------------------------
git status --short
echo   ----------------------------------------------------------------------
choice /c ON /m "      Publier ces modifications"
if errorlevel 2 goto :annule

set "MSG=%~1"
if defined MSG goto :msg_ok
set /p "MSG=      Message du commit (Entree = message automatique) : "
if not defined MSG set "MSG=Mise a jour du %date% a %time:~0,5%"
:msg_ok
git commit -q -m "%MSG%"
if errorlevel 1 goto :err_commit
echo   [4/5] Commit enregistre : %MSG%
goto :envoi

:rien_a_publier
echo   [4/5] Aucune modification locale depuis la derniere publication.

REM --- 5. Synchronisation et envoi ----------------------------------------------
:envoi
git ls-remote --exit-code origin refs/heads/%BR% >nul 2>&1
if errorlevel 3 goto :err_reseau
if errorlevel 2 goto :pousser
REM Modifications faites directement sur GitHub (README...) : integrees avant l'envoi.
git pull -q --rebase --autostash origin %BR%
if errorlevel 1 goto :err_rebase
:pousser
echo   [5/5] Envoi vers GitHub (une fenetre de connexion peut s'ouvrir la premiere fois)...
git push -u origin %BR%
if errorlevel 1 goto :err_push

echo.
echo ----------------------------------------------------------------------
echo   Publication terminee : %PAGE%
echo ----------------------------------------------------------------------
echo.
pause
endlocal
exit /b 0


:annule
git reset -q
echo   Publication annulee : rien n'a ete envoye.
goto :sortie_erreur
:err_git
echo   [X] git est necessaire : https://git-scm.com/download/win
goto :sortie_erreur
:err_identite
echo   [X] Un nom et une adresse e-mail sont necessaires pour publier.
goto :sortie_erreur
:err_creation
echo   [X] La creation du depot %NOM_DEPOT% a echoue. Verifiez que vous etes
echo       connecte a GitHub avec le compte dfavre69-coder (gh auth status).
goto :sortie_erreur
:err_reseau
echo   [X] Impossible de joindre %DEPOT%
echo       Verifie ta connexion Internet, puis relance publier_github.bat.
goto :sortie_erreur
:err_prive
git reset -q
echo   [X] Des fichiers personnels allaient etre publies (configuration, voix
echo       ou environnement). Verifie le fichier .gitignore avant de relancer.
goto :sortie_erreur
:err_commit
echo   [X] Le commit a echoue (voir les messages ci-dessus).
goto :sortie_erreur
:err_rebase
git rebase --abort >nul 2>&1
echo   [X] Les modifications locales et celles de GitHub touchent les memes
echo       lignes. Rien n'a ete envoye ; ton commit est conserve localement.
echo       Resous le conflit (git pull --rebase), puis relance ce script.
goto :sortie_erreur
:err_push
echo   [X] L'envoi a echoue. Causes frequentes : connexion GitHub refusee
echo       (reconnecte-toi dans la fenetre qui s'ouvre) ou droits insuffisants.
goto :sortie_erreur
:sortie_erreur
echo.
pause
endlocal
exit /b 1
