@echo off
echo Starting Drug Detector...

:: Set project directory
cd /d C:\Users\SATHWIK\OneDrive\Desktop\drug-detector-api

:: Activate virtual environment
call venv\Scripts\activate

:: Check if port 8000 is in use and terminate
netstat -aon | findstr :8000 | findstr LISTENING >nul
if %ERRORLEVEL% == 0 (
    echo Port 8000 in use. Freeing...
    for /f "tokens=5" %%p in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do (
        taskkill /PID %%p /F
    )
)

:: Start Uvicorn server and get its PID
start /B uvicorn app:app --host 0.0.0.0 --port 8000
for /f "tokens=2" %%i in ('tasklist ^| findstr uvicorn') do set UVICORN_PID=%%i

:: Wait for server to be responsive using PowerShell
:CHECK_SERVER
powershell -Command "try { Invoke-WebRequest -Uri http://localhost:8000/health -UseBasicParsing | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Waiting for server...
    timeout /t 1 >nul
    goto CHECK_SERVER
)

:: Open browser
start "" http://localhost:8000

echo Drug Detector started!

:: Keep the script running to handle Ctrl+C
:LOOP
timeout /t 1 >nul
goto LOOP

:: Trap Ctrl+C to kill Uvicorn and exit
:EXIT
if defined UVICORN_PID (
    taskkill /PID %UVICORN_PID% /F >nul 2>&1
)
exit