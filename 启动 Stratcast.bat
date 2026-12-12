@echo off
setlocal
pushd "%~dp0" >nul

if exist "%~dp0Stratcast.exe" (
    start "" "%~dp0Stratcast.exe" %*
    popd >nul
    exit /b 0
)

if exist "%~dp0.venv\Scripts\python.exe" (
    echo [Stratcast] Stratcast.exe 未找到，正在通过本地虚拟环境启动...
    "%~dp0.venv\Scripts\python.exe" -m stratcast.cli.app ui --port 8420 %*
) else (
    echo [Stratcast] 尚未完成环境初始化，请先运行 scripts\setup_env.bat
    pause
)

set "EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %EXIT_CODE%
