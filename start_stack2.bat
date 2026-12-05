@echo off
REM Launcher (07.11): runs run_stack2_cpu.bat in its own minimized BelowNormal window, outside any tool process tree.
REM Start: double-click, or explorer.exe D:\avitoTech\competition\start_stack2.bat
cd /d D:\avitoTech\competition
start "stack2 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack2_cpu.bat > D:\avitoTech\competition\run_stack2_cpu_console2.log 2>&1"
