@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto first
".venv\Scripts\python.exe" create_admin.py
pause
exit /b
:first
echo Run start.bat first, then run this again.
pause
