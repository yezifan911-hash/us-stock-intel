@echo off
cd /d "%~dp0"
echo Running Full US Stock Intelligence Collection Pipeline...
".venv\Scripts\python.exe" src\pipeline.py --mode full
pause
