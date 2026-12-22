@echo off
cd /d "%~dp0"
echo Installing libraries...
python -m pip install opencv-python numpy imageio-ffmpeg pyinstaller || goto :fail
echo Building PixelStudio.exe (this can take a few minutes)...
python -m PyInstaller --noconfirm --clean --onefile --name PixelStudio --collect-all imageio_ffmpeg pixel_studio.py || goto :fail
echo.
echo Done. Your program is dist\PixelStudio.exe
pause
exit /b 0
:fail
echo.
echo Build failed. Check that Python is installed and added to PATH.
pause
exit /b 1
