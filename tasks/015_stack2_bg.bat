@echo off
REM stack v2 on CPU in a separate minimized window (does not block the GPU queue):
REM OOF score of nn_aux_e8b + causal features only (STACK_DROP in run_stack2_cpu.bat removes pop_*)
if exist runs\tr_stack2\submission.parquet (echo done > tasks\015_stack2_bg.done & exit /b 0)
if not exist runs\nn_aux_e8b\submission.parquet (echo stack2: nn_aux_e8b not ready & exit /b 0)
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'tr_stack2|nnfeat.*e8b' -and $_.Name -eq 'python3.10.exe' }) { exit 1 } else { exit 0 }"
if errorlevel 1 (echo stack2: already running & exit /b 0)
start "stack2 CPU" /min cmd /c "D:\avitoTech\competition\run_stack2_cpu.bat > D:\avitoTech\competition\run_stack2_cpu_console.log 2>&1"
