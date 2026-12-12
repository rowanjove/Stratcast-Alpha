@echo off
setlocal
pushd "%~dp0" >nul

if "%~1"=="" (
    echo Starting Stratcast local workbench at http://127.0.0.1:8420 ...
    uv run stratcast ui --port 8420
) else (
    uv run stratcast %*
)

set "EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %EXIT_CODE%
