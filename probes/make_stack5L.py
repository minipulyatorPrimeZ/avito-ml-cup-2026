"""19.11 (H05): run_stack5L_cpu.bat + start_stack5L.bat — стек v5 + признаки канала (feats\\lead_stk) -> tr_stack5L, бленд eq_L7sL."""
import os

F9 = (r"%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis,%FEATS%\nn_cv_e8,%FEATS%\nn_cv_e12,%FEATS%\nn_cv_e16,"
      r"%FEATS%\nn_pair24,%FEATS%\nn_pair12,%FEATS%\nn_pair12s33,%FEATS%\lead_stk")
L7 = (r"runs\nn_pair12_lead_e12_s55,runs\nn_pair12_lead_e12_s57,runs\nn_pair12_lead_e12_all_s61,runs\nn_cv_lead_s50,runs\nn_cv_lead_s54,"
      r"runs\nn_cv_lead_do05_s56,runs\nn_cv_lead_all_s62")


def write(p, lines):
    txt = "\r\n".join(lines) + "\r\n"
    assert all(ord(c) >= 32 or c in "\r\n" for c in txt), p
    with open(p + ".tmp", "wb") as fh:
        fh.write(txt.encode("ascii"))
    os.replace(p + ".tmp", p)
    print(txt)


write(r"D:\avitoTech\competition\run_stack5L_cpu.bat", [
    "@echo off",
    r"REM === 19.11 (H05) stack v5 features + channel features (feats\lead_stk, 27_lead_stack.py) -> tr_stack5L; blend eq_L7sL = eq_L7 + 2*tr_stack5L ===",
    "chcp 65001 > nul",
    r"cd /d D:\avitoTech\competition",
    "set PYTHONIOENCODING=utf-8",
    "set PYTHONUNBUFFERED=1",
    "set PY=python3.10",
    r"set DATA=D:\avitoTech\competition\competition",
    r"set FEATS=D:\avitoTech\feats",
    "set FL=" + F9,
    "set STACK_DROP=pop_hist,pop_cand,pop_cand_rk",
    "set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500 --ff 0.5",
    r"set TEMP=D:\avitoTech\tmp",
    r"set TMP=D:\avitoTech\tmp",
    r"if not exist %FEATS%\lead_stk\DONE (echo lead_stk not ready & goto :eof)",
    r"if exist runs\tr_stack5L\submission.parquet (echo tr_stack5L: already done) else (",
    r'  %PY% 03_train.py train --feats %FL% --data "%DATA%" --out runs\tr_stack5L --no-pos %STACK_OPTS% --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack5L.log 2>&1',
    ")",
    r"if exist runs\eq_L7sL\submission.parquet (echo eq_L7sL: already done) else (",
    r"  if exist runs\tr_stack5L\submission.parquet %PY% blend_eq.py --runs " + L7 + r',runs\tr_stack5L,runs\tr_stack5L --data "%DATA%" --out runs\eq_L7sL > runs_eq_L7sL.log 2>&1',
    ")",
    "echo DONE",
])
write(r"D:\avitoTech\competition\start_stack5L.bat", [
    "@echo off",
    r"REM Launcher (19.11): run_stack5L_cpu.bat in its own minimized BelowNormal window. Start: explorer.exe D:\avitoTech\competition\start_stack5L.bat",
    r"cd /d D:\avitoTech\competition",
    r'start "stack5L CPU" /min /belownormal cmd /c "D:\avitoTech\competition\run_stack5L_cpu.bat > D:\avitoTech\competition\run_stack5L_cpu_console.log 2>&1"',
])
