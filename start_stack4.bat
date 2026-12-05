@echo off
REM Launcher (08.11): runs run_stack4_cpu.bat in its own minimized BelowNormal window, outside any tool process tree.
REM Start: explorer.exe D:\avitoTech\competition\start_stack4.bat
cd /d D:\avitoTech\competition
start "stack4 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack4_cpu.bat > D:\avitoTech\competition\run_stack4_cpu_console.log 2>&1"
