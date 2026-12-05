@echo off
REM 08.11 stack v3 on CPU in a separate minimized window (does not block the GPU queue): nn_cv_e8 OOF + covis -> tr_stack3cv -> eq_v3
if exist runs\eq_v3\submission.parquet (echo done > tasks\024d_stack3_bg.done & exit /b 0)
if not exist runs\nn_cv_e8\submission.parquet (echo stack3: nn_cv_e8 not ready & exit /b 0)
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'tr_stack3cv|nnfeat.*nn_cv_e8' -and $_.Name -eq 'python3.10.exe' }) { exit 1 } else { exit 0 }"
if errorlevel 1 (echo stack3: already running & exit /b 0)
start "stack3 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack3_cpu.bat > D:\avitoTech\competition\run_stack3_cpu_console.log 2>&1"
