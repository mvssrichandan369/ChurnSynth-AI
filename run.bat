@echo off
rem Re-launch inside a window that never closes by itself, so errors stay readable.
if "%~1"=="inner" goto main
start "ChurnSynth AI" cmd /k call "%~f0" inner
exit /b

:main
title ChurnSynth AI
cd /d "%~dp0"

rem ---- locate the project folder
if exist "app\streamlit_app.py" if exist "requirements.txt" goto found
if exist "churnsynth-ai\app\streamlit_app.py" cd churnsynth-ai
if exist "app\streamlit_app.py" if exist "requirements.txt" goto found
echo Could not find the project files (app folder + requirements.txt) here:
echo   %CD%
echo Put run.bat inside the unzipped churnsynth-ai folder and run it again.
goto end

:found
echo Project folder: %CD%
echo.

rem ---- find a working Python (the Microsoft Store "python" stub does not count)
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>nul
if not defined PY if not errorlevel 1 set "PY=python"
if not defined PY goto nopython
echo Using: %PY%
%PY% --version
echo.

if exist ".venv\Scripts\python.exe" goto havevenv
echo [1/3] Creating virtual environment...
%PY% -m venv .venv
if errorlevel 1 goto fail
:havevenv

if exist ".venv\.installed" goto run
echo [2/3] Installing dependencies - first run only, takes a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo done> ".venv\.installed"

:run
if not exist ".env" if exist ".env.example" copy /y ".env.example" ".env" >nul
echo.
echo [3/3] Starting ChurnSynth AI at http://localhost:8501
echo Leave this window open while you use the app. Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.port 8501
goto end

:nopython
echo Python was not found. Install Python 3.11 - 3.13 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" on the first screen of the installer.
goto end

:fail
echo.
echo Something failed - read the messages above. If the problem is a package install,
echo send me the last 15 lines and the output of: python --version

:end
echo.
echo (This window stays open. Close it when you are done.)
