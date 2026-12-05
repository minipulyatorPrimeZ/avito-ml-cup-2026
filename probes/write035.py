import os
lines = [
    "@echo off",
    "REM stack with e12 OOF on CPU in a separate minimized window (does not block the GPU queue); also builds the blend",
    "REM eq_e8b_e12_stack (e8b + e12 + 2 x tr_stack_e12) for the morning submission.",
    r"if exist runs\eq_e8b_e12_stack\submission.parquet (echo done > tasks\035_stack_e12_bg.done & exit /b 0)",
    r"if not exist runs\nn_aux_e12\submission.parquet (echo stack_e12: nn_aux_e12 not ready & exit /b 0)",
    "powershell -NoProfile -Command \"if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'tr_stack_e12|nnfeat.*e12' -and $_.Name -eq 'python3.10.exe' }) { exit 1 } else { exit 0 }\"",
    "if errorlevel 1 (echo stack_e12: already running & exit /b 0)",
    r'start "stack e12 CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack_e12_cpu.bat > D:\avitoTech\competition\run_stack_e12_cpu_console.log 2>&1"',
]
p = r"D:\avitoTech\competition\tasks\035_stack_e12_bg.bat"
open(p + ".tmp", "w", encoding="ascii", newline="\r\n").write("\n".join(lines) + "\n")
os.replace(p + ".tmp", p)
print(open(p, encoding="ascii").read())
