@echo off
REM Launcher (19.11): run_stack5L_cpu.bat in its own minimized BelowNormal window. Start: explorer.exe D:\avitoTech\competition\start_stack5L.bat
cd /d D:\avitoTech\competition
start "stack5L CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack5L_cpu.bat > D:\avitoTech\competition\run_stack5L_cpu_console.log 2>&1"
