@echo off
rem Menu for the FLIR A70 thermography tools. Double-click this file.
setlocal enabledelayedexpansion
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (set PY=py) else (set PY=python)

:menu
cls
echo ==========================================================
echo   FLIR A70 THERMOGRAPHY
echo ==========================================================
echo.
echo   1.  Web interface          live image in your browser
echo   2.  Desktop viewer         live image in a window
echo   3.  Take one capture
echo   4.  Take 20 captures       one every half second
echo.
echo   5.  Analyse newest capture
echo   6.  Analyse newest, with histogram
echo   7.  Analyse all, one sheet
echo.
echo   8.  Tidy old captures into folders
echo   9.  Extract a colour palette from the camera
echo.
echo   0.  Quit
echo.
set "choice="
set /p "choice=Choose a number, then press Enter: "

if "%choice%"=="1" goto webui
if "%choice%"=="2" goto viewer
if "%choice%"=="3" goto capture1
if "%choice%"=="4" goto capture20
if "%choice%"=="5" goto analyse
if "%choice%"=="6" goto analysehist
if "%choice%"=="7" goto montage
if "%choice%"=="8" goto tidy
if "%choice%"=="9" goto palette
if "%choice%"=="0" exit /b 0
goto menu

:webui
echo.
echo Starting. Your browser will open in a moment.
echo Leave this window open while you use it; close it with Ctrl+C.
echo.
start "" http://127.0.0.1:8070/
%PY% tools\webui.py
goto done

:viewer
echo.
echo Keys:  s save   p palette   a auto/fixed scale   n shutter   q quit
echo.
%PY% tools\viewer.py
goto done

:capture1
%PY% tools\capture.py
goto done

:capture20
%PY% tools\capture.py -n 20 --interval 0.5
goto done

:analyse
%PY% tools\analyze.py
goto done

:analysehist
%PY% tools\analyze.py --hist
goto done

:montage
%PY% tools\analyze.py --all --montage
goto done

:tidy
echo.
echo Showing what would move. Nothing is changed yet.
echo.
%PY% tools\tidy_captures.py --dry-run
echo.
set "go="
set /p "go=Move them now? Type y then Enter: "
if /i "!go!"=="y" %PY% tools\tidy_captures.py
goto done

:palette
echo.
echo Pick the palette you want in the camera's own web page first,
echo and set Colorization to linear. Point the camera at something
echo with a wide spread of temperatures.
echo.
set "name="
set /p "name=Palette name (for example Iron): "
if "!name!"=="" goto menu
%PY% tools\extract_palette.py --name "!name!" --frames 40
goto done

:done
echo.
pause
goto menu
