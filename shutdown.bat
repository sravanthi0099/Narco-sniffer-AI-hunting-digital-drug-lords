@echo off
echo Stopping Drug Detector...

:: Find and kill Uvicorn process on port 8000
for /f "tokens=5" %%i in ('netstat -aon ^| findstr :8000') do (
    echo Terminating process with PID %%i...
    taskkill /PID %%i /F
)

timeout /t 2
echo Server stopped.