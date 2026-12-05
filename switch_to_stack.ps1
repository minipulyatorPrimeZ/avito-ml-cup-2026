# После последнего быстрого теста (nn_aux_bmlp): остановить more4 -> стекинг -> когда GPU свободен, снова more4 (e3_ema, deep)
Set-Location D:\avitoTech\competition
while (-not (Test-Path runs\nn_aux_bmlp\submission.parquet)) { Start-Sleep 15 }
Start-Sleep 5
Get-CimInstance Win32_Process | Where-Object { ($_.CommandLine -match 'run_nn_more4\.bat') -or ($_.Name -eq 'python3.10.exe' -and $_.CommandLine -match 'nn_aux_e3_ema|nn_aux_deep_e3') } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; "остановлен $($_.ProcessId) $($_.Name)" }
Start-Process -FilePath cmd.exe -ArgumentList '/c', 'D:\avitoTech\competition\run_stack.bat > D:\avitoTech\competition\run_stack_console.log 2>&1' -WindowStyle Hidden
while (-not (Test-Path runs\nn_oof\submission.parquet)) { Start-Sleep 30 }
Start-Sleep 10
cmd /c "D:\avitoTech\competition\run_nn_more4.bat" > D:\avitoTech\competition\run_nn_more4b_console.log
