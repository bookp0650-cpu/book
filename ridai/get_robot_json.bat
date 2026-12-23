@echo off
rem ============================================================
rem  Fetch the robot's latest book list (master_current.json)
rem  from the robot PC via scp, then start the game with it.
rem
rem  Usage (on the Windows game PC):
rem    get_robot_json.bat          fetch + start game
rem    get_robot_json.bat fetch    fetch only
rem ============================================================
setlocal
cd /d "%~dp0"

rem ---- edit here if needed ----
set ROBOT=book@192.168.2.100
set REMOTE=/home/book/pro_book_SAM3/pro_hand_book_python/master_json/master_current.json
set LOCAL=robot_latest.json
rem -----------------------------

scp -o ConnectTimeout=5 -o BatchMode=yes "%ROBOT%:%REMOTE%" "%LOCAL%.tmp"
if errorlevel 1 (
    echo [ERROR] Could not fetch from %ROBOT%. Check LAN cable / IP / SSH key.
    if exist "%LOCAL%.tmp" del "%LOCAL%.tmp"
    pause
    exit /b 1
)
move /y "%LOCAL%.tmp" "%LOCAL%" >nul
echo [OK] %ROBOT%:%REMOTE% -^> %CD%\%LOCAL%

if /i "%~1"=="fetch" exit /b 0

python ridaisai_game.py --robot-master "%LOCAL%" %2 %3 %4 %5 %6 %7 %8 %9
