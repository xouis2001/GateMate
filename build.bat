@echo off
echo ============================================================
echo   GateMate - Build Script
echo ============================================================
echo.

:: 检查 PyInstaller
python -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo [1/3] Installing PyInstaller...
    python -m pip install pyinstaller
) else (
    echo [1/3] PyInstaller already installed.
)

:: 清理旧构建
echo [2/3] Cleaning old build...
if exist "dist" rmdir /s /q dist
if exist "build" rmdir /s /q build

:: 开始打包
echo [3/3] Building executable...
python -m PyInstaller build.spec --clean

echo.
if exist "dist\GateMate.exe" (
    echo ============================================================
    echo   BUILD SUCCESS!
    echo   Executable: dist\GateMate.exe
    echo ============================================================
    echo.
    echo Next steps:
    echo   1. Copy dist\GateMate.exe to your working directory
    echo   2. Copy config.yaml to the SAME directory as the .exe
    echo   3. Double-click GateMate.exe to run!
) else (
    echo ============================================================
    echo   BUILD FAILED! Please check the error messages above.
    echo ============================================================
)

echo.
pause
