@echo off
REM Launcher (14.11): runs run_stack6_cpu.bat in its own minimized BelowNormal window, outside any tool process tree.
REM Start: explorer.exe D:\avitoTech\competition\start_stack6.bat
cd /d D:\avitoTech\competition
start "stack6 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack6_cpu.bat > D:\avitoTech\competition\run_stack6_cpu_console.log 2>&1"
