@echo off
REM Launcher (08.11): stack v2 tuning in its own minimized BelowNormal window. Start: explorer.exe D:\avitoTech\competition\start_stack2_tune.bat
cd /d D:\avitoTech\competition
start "stack2 tune CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack2_tune.bat > D:\avitoTech\competition\run_stack2_tune_console.log 2>&1"
