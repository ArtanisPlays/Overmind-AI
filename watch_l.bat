@echo off
rem Watch the best L. Goes on with the last world, or begins a new island with "watch_l.bat new".
cd /d "%~dp0"
set BRAIN=saves\v33_l_gen8\recorder_leaning.pt
if /i "%~1"=="new" goto new
if exist "saves\large\latest.pt" (
  ".venv\Scripts\python.exe" main.py --size large --watch
  goto end
)
:new
".venv\Scripts\python.exe" main.py --new --brain "%BRAIN%" --map-size 128 --watch
:end
if errorlevel 1 pause
