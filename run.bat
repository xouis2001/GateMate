@echo off
chcp 65001 >nul 2>&1
GateMate.exe %*
if errorlevel 1 (
    echo.
    echo 程序运行出错，请检查上方错误信息。
    pause
)
