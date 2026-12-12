@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0.." >nul

echo ========================================================
echo   Stratcast 首次运行环境初始化
echo ========================================================
echo 项目根目录: %CD%
echo.

where uv >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 uv。请先安装 uv (https://docs.astral.sh/uv/) 或手动配置 Python 3.12 环境。
    pause
    popd >nul
    exit /b 1
)

echo [1/4] 同步 Python 3.12 本地虚拟环境 (.venv)...
uv sync
if errorlevel 1 (
    echo [错误] Python 依赖同步失败。
    pause
    popd >nul
    exit /b 1
)

if not exist "web\dist\index.html" (
    echo [2/4] 构建生产环境前端静态资源 (web\dist)...
    where node >nul 2>nul
    if errorlevel 1 (
        echo [错误] 未检测到 Node.js 且 web\dist\index.html 缺失，无法构建前端界面。
        pause
        popd >nul
        exit /b 1
    )
    pushd web >nul
    if not exist "node_modules" call npm install
    call npm run build
    if errorlevel 1 (
        popd >nul
        echo [错误] 前端生产构建失败。
        pause
        popd >nul
        exit /b 1
    )
    popd >nul
) else (
    echo [2/4] 已存在前端生产构建 (web\dist)，跳过重复编译。
)

echo [3/4] 校验本地数据库与运行配置...
uv run stratcast doctor --offline --json >nul
if errorlevel 1 (
    echo [警告] stratcast doctor 返回非零状态，请查看上方输出或稍后运行修复脚本。
)

if not exist "Stratcast.exe" (
    echo [4/4] 生成 Windows 双击启动器 Stratcast.exe...
    powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\build_release.ps1"
) else (
    echo [4/4] Stratcast.exe 已就绪。
)

echo.
echo ========================================================
echo   初始化完成！现在可以直接双击根目录 Stratcast.exe 启动。
echo ========================================================
pause
popd >nul
exit /b 0
