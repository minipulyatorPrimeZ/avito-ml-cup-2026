@echo off
REM Launcher (08.11): runs run_stack_cv.bat in its own minimized BelowNormal window, outside any tool process tree.
REM Start: explorer.exe D:\avitoTech\competition\start_stack_cv.bat
cd /d D:\avitoTech\competition
start "stack cv CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack_cv.bat > D:\avitoTech\competition\run_stack_cv_console.log 2>&1"
