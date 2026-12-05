@echo off
REM Launcher (07.11): starts the queue run_night.bat in its own minimized BelowNormal window.
REM Children inherit BelowNormal. Console log gets the next free number: run_night<N>_console.log.
REM Start it by double-click, or from a tool shell with: explorer.exe D:\avitoTech\competition\start_queue.bat
REM (explorer runs it from the desktop shell, so the queue does not die when a tool shell is closed).
set N=7
:find
if exist D:\avitoTech\competition\run_night%N%_console.log (set /a N+=1 & goto find)
start "avito queue %N%" /min /belownormal cmd /c "D:\avitoTech\competition\run_night.bat > D:\avitoTech\competition\run_night%N%_console.log 2>&1"
