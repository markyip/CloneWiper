@echo off
REM Optimized build script for Windows EXE using PyInstaller
REM This version uses a spec file for better control over what gets included

echo ========================================
echo CloneWiper Windows Build Script (Optimized)
echo ========================================
echo.
echo Note: For GPU-accelerated ORB support, ensure you have:
echo   - CUDA toolkit installed
echo   - CUDA-enabled OpenCV (opencv-contrib-python or custom build)
echo   - Set use_orb_gpu=True in core/engine.py if GPU is available
echo.

REM Check if PyInstaller is installed
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo PyInstaller not found. Installing...
    pip install pyinstaller
    if errorlevel 1 (
        echo Failed to install PyInstaller. Please install manually: pip install pyinstaller
        pause
        exit /b 1
    )
)

REM Check if favicon.ico exists
set ICON_ARG=
set ICON_DATA=
if exist "icons\favicon.ico" (
    set ICON_ARG=--icon=icons\favicon.ico
    set ICON_DATA=icons\favicon.ico
) else if exist "favicon.ico" (
    set ICON_ARG=--icon=favicon.ico
    set ICON_DATA=favicon.ico
) else (
    echo Warning: favicon.ico not found. Building without icon...
)

echo.
echo Cleaning previous builds...
REM Try to close CloneWiper.exe if it's running
echo Checking for running CloneWiper.exe...
tasklist /FI "IMAGENAME eq CloneWiper.exe" 2>NUL | find /I /N "CloneWiper.exe">NUL
if "%ERRORLEVEL%"=="0" (
    echo CloneWiper.exe is running. Attempting to close it...
    taskkill /F /IM CloneWiper.exe >NUL 2>&1
    if errorlevel 1 (
        echo Warning: Could not close CloneWiper.exe. Please close it manually and try again.
        pause
        exit /b 1
    )
    echo Waiting for process to terminate...
    timeout /t 2 /nobreak >NUL
)

REM Clean build directories
echo Removing old build files...
if exist "build" (
    rmdir /s /q "build" 2>NUL
    if exist "build" (
        echo Warning: Could not remove build directory. Some files may be locked.
    )
)
if exist "dist" (
    rmdir /s /q "dist" 2>NUL
    if exist "dist" (
        echo Warning: Could not remove dist directory. Some files may be locked.
        echo Please close CloneWiper.exe and any file explorers that may have the folder open.
        pause
        exit /b 1
    )
)
echo.
echo Building executable from CloneWiper.spec...
echo This may take several minutes...
echo.
REM Do not add --exclude-module=distutils: PyInstaller hook-distutils conflicts with ExcludedModule on Python 3.12+.
REM The spec file drops unused Qt SQL, QML, and ONNX GPU plugins.

pyinstaller --noconfirm CloneWiper.spec

if errorlevel 1 (
    echo.
    echo Build failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo Build completed successfully!
echo ========================================
echo.
echo Executable location: dist\CloneWiper.exe
echo.
echo Cleaning build directory (not needed after build)...
if exist "build" rmdir /s /q "build"
echo.
echo Note: If the file is still large, consider:
echo   - Using UPX compression (if available)
echo   - Creating a spec file for more fine-grained control
echo   - Removing unused dependencies from your environment
echo.
pause

