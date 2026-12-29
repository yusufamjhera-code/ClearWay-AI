@echo off
TITLE ClearWay AI - Installation Setup
color 0A

echo ===================================================
echo       ClearWay AI - System Setup and Installer
echo ===================================================
echo.

:: Check specifically for Python 3.13 using the Windows Python Launcher
py -3.13 --version >nul 2>&1
IF %ERRORLEVEL% EQU 0 GOTO PYTHON_FOUND

echo [ERROR] Python 3.13 was not found!
echo Your system's default Python might be 3.12 or older.
echo Please install Python 3.13 from python.org to run this project.
pause
exit /b

:PYTHON_FOUND
echo [1/4] Python 3.13 detected. Setting up the environment...
IF EXIST "venv_win" GOTO VENV_EXISTS

echo [1/4] Creating virtual environment (venv_win) using Python 3.13...
py -3.13 -m venv venv_win
GOTO VENV_DONE

:VENV_EXISTS
echo [1/4] Virtual environment already exists.

:VENV_DONE
echo.
echo [2/4] Activating virtual environment and installing dependencies...
echo This will download necessary AI libraries like PyTorch and OpenCV. 
echo It may take 5-10 minutes depending on internet speed...
call venv_win\Scripts\activate.bat
python -m pip install --upgrade pip

if exist "requirements.txt" (
    pip install -r requirements.txt
) else (
    echo [WARNING] requirements.txt not found!
)

echo.
echo [3/4] Creating the 1-Click Run script...
echo @echo off > "Run_ClearWayAI.bat"
echo TITLE ClearWay AI >> "Run_ClearWayAI.bat"
echo call venv_win\Scripts\activate.bat >> "Run_ClearWayAI.bat"
echo python main.py >> "Run_ClearWayAI.bat"
echo pause >> "Run_ClearWayAI.bat"

echo.
echo [4/4] Creating Desktop Shortcut for easy access...
set SCRIPT_DIR=%~dp0
set SHORTCUT_PATH=%USERPROFILE%\Desktop\ClearWay AI.lnk
set TARGET_PATH=%SCRIPT_DIR%Run_ClearWayAI.bat

powershell -Command "$wshell = New-Object -ComObject WScript.Shell; $shortcut = $wshell.CreateShortcut('%SHORTCUT_PATH%'); $shortcut.TargetPath = '%TARGET_PATH%'; $shortcut.WorkingDirectory = '%SCRIPT_DIR%'; $shortcut.Save()"

echo.
echo ===================================================
echo               INSTALLATION COMPLETE!
echo ===================================================
echo A shortcut named "ClearWay AI" has been placed on the Desktop.
echo You can now close this window and double-click the shortcut to start!
echo.
pause
