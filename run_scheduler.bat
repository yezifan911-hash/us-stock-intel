@echo off
cd /d "%~dp0"
echo Starting US Eastern Time Automated Scheduler...
".venv\Scripts\python.exe" src\scheduler.py
pause
