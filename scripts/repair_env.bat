@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0.." >nul

echo ========================================================
echo   Stratcast 运行环境修复 (保留数据库、模型与用户作业)
echo ========================================================
echo 项目根目录: %CD%
echo.

where uv >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 uv，无法自动修复 Python 虚拟环境。
    pause
    popd >nul
    exit /b 1
)

echo [1/4] 校验并修复 Python 虚拟环境...
uv sync --frozen
if errorlevel 1 (
    echo [警告] 尝试非锁定模式同步虚拟环境...
    uv sync
    if errorlevel 1 (
        echo [错误] 虚拟环境修复失败。
        pause
        popd >nul
        exit /b 1
    )
)

echo [2/4] 校验数据库完整性 (不修改用户数据)...
.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/stratcast.db'); print('SQLite integrity:', c.execute('PRAGMA integrity_check').fetchone()[0]); c.close()"
if errorlevel 1 (
    echo [警告] 数据库完整性检查失败或尚未初始化。
)

echo [3/4] 重新执行正式发布构建 (图标 + 前端生产包 + Stratcast.exe)...
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\build_release.ps1"
if errorlevel 1 (
    echo [错误] 发布构建失败。
    pause
    popd >nul
    exit /b 1
)

echo [4/4] 运行健康自检...
uv run stratcast doctor --offline
echo.
echo 修复完成！可直接双击 Stratcast.exe 启动。
pause
popd >nul
exit /b 0
