@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "URL=https://github.com/vaibhav-srivastava-1/NextGenMedScan/releases/latest/download/models.zip"

rem Skip setup if it already finished for this requirements.txt
if not exist ".venv\installed.txt" goto setup
fc /b requirements.txt ".venv\installed.txt" >nul 2>&1 || goto setup
"%PY%" -c "import sys" >nul 2>&1 || goto setup
goto models

:setup
echo First-time setup. This needs internet and can take 10 minutes or more.
if exist "%PY%" "%PY%" -c "import sys; sys.exit(sys.version_info[:2] != (3,10))" >nul 2>&1 && goto install
if exist .venv rmdir /s /q .venv
py -3.10 -m venv .venv >nul 2>&1 && goto install
set "PY310=%LocalAppData%\Programs\Python\Python310\python.exe"
if not exist "%PY310%" winget install -e --id Python.Python.3.10 --scope user --accept-source-agreements --accept-package-agreements
if not exist "%PY310%" goto nopython
"%PY310%" -m venv .venv || goto failed

:install
winget install -e --id Microsoft.VCRedist.2015+.x64 --accept-source-agreements --accept-package-agreements
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt || goto failed
copy /y requirements.txt ".venv\installed.txt" >nul

:models
if not exist models mkdir models
if exist "models\resnet50_cxr.keras" if exist "models\pneumonia_resnet50.keras" goto run
if not exist models.zip echo Downloading the models...
if not exist models.zip curl.exe -L -f -o models.part "%URL%" && ren models.part models.zip
if not exist models.zip goto nomodels
tar.exe -xf models.zip -C models || goto badzip
if not exist "models\pneumonia_resnet50.keras" goto badzip
if not exist "models\resnet50_cxr.keras" goto badzip
del models.zip

:run
if not exist instance mkdir instance
if not exist "instance\secret.txt" "%PY%" -c "import secrets; print(secrets.token_hex(32))" > "instance\secret.txt"
set /p SECRET_KEY=<"instance\secret.txt"
echo Starting. The browser opens when ready. Keep this window open.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{$c=New-Object Net.Sockets.TcpClient('127.0.0.1',5001);$c.Close();Start-Process 'http://127.0.0.1:5001';break}catch{Start-Sleep 1}}"
"%PY%" -m waitress --listen=127.0.0.1:5001 wsgi:app
pause
exit /b

:nopython
echo Could not install Python. Install Python 3.10 from python.org, then run this again.
pause
exit /b 1
:nomodels
if exist models.part del models.part
echo Could not download the models. Put models.zip next to start.bat and run again.
pause
exit /b 1
:badzip
del models.zip
echo models.zip is incomplete or wrong. Run this again.
pause
exit /b 1
:failed
echo Setup failed. Take a screenshot of the error above.
pause
exit /b 1
