@echo off
setlocal
cd /d "%~dp0"
set "GROQ_API_KEY="
set "GROQ_MODEL="
set "GROQ_PRIMARY_MODEL="
set "GROQ_FALLBACK_MODEL="
set "JARVIS_GROQ_MODEL="
set "JARVIS_GROQ_FALLBACK_MODEL="
echo Starting JARVIS AI 3.0 Desktop Application...
cd frontend
if "%~1"=="--build" goto build_and_run
if not exist "dist\index.html" goto build_and_run
if not exist "dist-electron\main.js" goto build_and_run
echo Using prebuilt desktop bundle (pass --build to rebuild)...
call npm run electron:launch
goto done

:build_and_run
echo Building desktop bundle...
call npm run electron:start

:done
