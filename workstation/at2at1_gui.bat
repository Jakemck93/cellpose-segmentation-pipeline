@echo off
rem Double-click to open the AT2 to AT1 GUI (napari). Right-click, Send to, Desktop for a shortcut.
rem Optional argument: an output folder to open, e.g.  at2at1_gui.bat D:\results\plate01
rem Works outside the Miniforge Prompt: it finds Miniforge and activates the at2at1 environment.
rem It runs "python -m at2at1", not at2at1.exe: Smart App Control and Device Guard policies can block
rem the unsigned .exe launchers pip builds at install time, which Windows has never seen before.
title AT2 to AT1 GUI
where conda >nul 2>nul && (
  call conda activate at2at1 && goto :run
)
for %%R in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3") do (
  if exist "%%~R\Scripts\activate.bat" (
    call "%%~R\Scripts\activate.bat" at2at1 && goto :run
  )
)
echo Could not find the at2at1 conda environment.
echo Open the Miniforge Prompt and run:  conda activate at2at1 ^&^& python -m at2at1 gui
pause
exit /b 1

:run
echo The AT2 to AT1 GUI is starting. Leave this window open: closing it closes the GUI.
python -m at2at1 gui %*
if errorlevel 1 pause
