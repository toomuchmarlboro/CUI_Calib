@echo off
rem Install the Python packages this project needs. Run once.
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (set PY=py) else (set PY=python)

echo Installing required packages...
echo.
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Done. You can close this window and run.bat next.
pause
exit /b 0

:failed
echo.
echo Installation failed. Check that Python is installed and on PATH,
echo then run this file again.
pause
exit /b 1
