@echo off
REM Launcher (11.11): runs run_stack5_cpu.bat in its own minimized BelowNormal window, outside any tool process tree.
REM Start: explorer.exe D:\avitoTech\competition\start_stack5.bat
cd /d D:\avitoTech\competition
start "stack5 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack5_cpu.bat > D:\avitoTech\competition\run_stack5_cpu_console.log 2>&1"
