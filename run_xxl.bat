@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" main.py --size xxl %*
if errorlevel 1 pause
