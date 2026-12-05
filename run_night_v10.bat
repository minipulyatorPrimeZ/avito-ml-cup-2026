@echo off
REM ======================================================================================================
REM  SINGLE QUEUE (v2). After a power cut just run run_night.bat again: finished steps are skipped,
REM  NN training resumes from last.pt (saved every 10 minutes).
REM  First waits until already running trainings (nn_rank / 03_train / 08_nnfeat) finish, so nothing runs twice.
REM  GPU: quick tests -> nn_oof -> nn_aux_e8 (8 ep, --istat) -> nn_aux_ist2 quick test (--istat --istat2)
REM       -> nn_aux_e6b (6 ep, flags from pick_flags2.py, seed 13) -> nn_aux_e3_ema -> nn_aux_deep_e3
REM  CPU (separate minimized windows): run_tr4.bat, run_stack_cpu.bat (after nn_oof)
REM ======================================================================================================
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp

echo waiting for running trainings to finish...
powershell -NoProfile -Command "while (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python3.10.exe' -and $_.CommandLine -match 'nn_rank.py|03_train.py|08_nnfeat.py' }) { Start-Sleep 30 }"

start "tr4 CPU" /min cmd /c "D:\avitoTech\competition\run_tr4.bat > D:\avitoTech\competition\run_tr4_console.log 2>&1"

REM ---- quick hypothesis tests (1 epoch, seed 1; baseline nn_aux = 0.3722)
if exist runs\nn_aux_ist\submission.parquet (echo nn_aux_ist: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_ist --aux-pos 0.3 --seed 1 --istat >> runs_nn_aux_ist.log 2>&1
)
if exist runs\nn_aux_catf\submission.parquet (echo nn_aux_catf: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_catf --aux-pos 0.3 --seed 1 --catf >> runs_nn_aux_catf.log 2>&1
)
if exist runs\nn_aux_bmlp\submission.parquet (echo nn_aux_bmlp: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_bmlp --aux-pos 0.3 --seed 1 --bias-mlp >> runs_nn_aux_bmlp.log 2>&1
)

REM ---- stacking NN (OOF for the 32 feature files) + CPU part
if exist runs\nn_oof\submission.parquet (echo nn_oof: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_oof --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 11 --ema 0.999 --istat --exclude-dir %FEATS%\train >> runs_nn_oof.log 2>&1
)
if exist runs\tr_stack_slow\submission.parquet (echo stack cpu: done) else (
  start "stack CPU" /min cmd /c "D:\avitoTech\competition\run_stack_cpu.bat > D:\avitoTech\competition\run_stack_cpu_console.log 2>&1"
)

REM ---- long run 1: 8 epochs with --istat (flags were chosen by pick_flags.py)
set EXTRA=
for /f "delims=" %%F in ('%PY% pick_flags.py 2^>^> runs_pick_flags.log') do set EXTRA=%%F
if exist runs\nn_aux_e8\submission.parquet (echo nn_aux_e8: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8 --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 12 %EXTRA% >> runs_nn_aux_e8.log 2>&1
)

REM ---- quick test: + history popularity and user x category CTR (vs nn_aux_ist = 0.3749)
if exist runs\nn_aux_ist2\submission.parquet (echo nn_aux_ist2: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_ist2 --aux-pos 0.3 --seed 1 --istat --istat2 >> runs_nn_aux_ist2.log 2>&1
)

REM ---- quick tests (07.11 16:00): finetune e8 on late train days 17-19.09 (drift: LGB on late days +0.0087)
REM      control nn_e8_ctrl: same number of steps on a random quarter of files, all days
if exist runs\nn_e8_late\submission.parquet (echo nn_e8_late: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_e8_late --aux-pos 0.3 --epochs 1 --eval-every 100000 --seed 21 --istat --init-from runs\nn_aux_e8 --day-min 11 --lr 1e-4 --warmup 100 >> runs_nn_e8_late.log 2>&1
)
if exist runs\nn_e8_ctrl\submission.parquet (echo nn_e8_ctrl: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_e8_ctrl --aux-pos 0.3 --epochs 1 --eval-every 100000 --seed 21 --istat --init-from runs\nn_aux_e8 --train-every 4 --train-offset 1 --lr 1e-4 --warmup 100 >> runs_nn_e8_ctrl.log 2>&1
)
if exist runs\nn_e8_late3\submission.parquet (echo nn_e8_late3: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_e8_late3 --aux-pos 0.3 --epochs 1 --eval-every 100000 --seed 21 --istat --init-from runs\nn_aux_e8 --day-min 11 --lr 3e-4 --warmup 100 >> runs_nn_e8_late3.log 2>&1
)

REM ---- quick test: + f4/f5 of history items (user's habits vs candidate) (vs nn_aux_ist = 0.3749)
if exist runs\nn_aux_hf\submission.parquet (echo nn_aux_hf: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_hf --aux-pos 0.3 --seed 1 --istat --hf >> runs_nn_aux_hf.log 2>&1
)

REM ---- quick test: category-specific slopes for in-feed z of f1..f5 (f2 effect depends on category)
if exist runs\nn_aux_fcat\submission.parquet (echo nn_aux_fcat: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_fcat --aux-pos 0.3 --seed 1 --istat --fcat >> runs_nn_aux_fcat.log 2>&1
)

REM ---- quick test: learned id embeddings of frequent items (>= 20 shows in train, 12_idvocab.py) (vs nn_aux_ist = 0.3749)
if exist runs\nn_aux_idemb\submission.parquet (echo nn_aux_idemb: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_idemb --aux-pos 0.3 --seed 1 --istat --idemb >> runs_nn_aux_idemb.log 2>&1
)

REM ---- architecture quick tests (07.11): 1 epoch, seed 1, --istat; vs nn_aux_ist = 0.3749
if exist runs\nn_l3_ist\submission.parquet (echo nn_l3_ist: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_l3_ist --aux-pos 0.3 --seed 1 --istat --layers 3 >> runs_nn_l3_ist.log 2>&1
)
if exist runs\nn_hl2_ist\submission.parquet (echo nn_hl2_ist: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_hl2_ist --aux-pos 0.3 --seed 1 --istat --hist-layers 2 >> runs_nn_hl2_ist.log 2>&1
)

REM ---- (cpop test removed 07.11: same-period popularity uses other users' LATER events = future leakage, see CLAUDE.md)

REM ---- architecture quick test: wider (d 192, 6 heads, lr 7e-4; d256 at lr 4e-4 lost earlier, lr was too low)
if exist runs\nn_d192_ist\submission.parquet (echo nn_d192_ist: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_d192_ist --aux-pos 0.3 --seed 1 --istat --d 192 --heads 6 --lr 7e-4 >> runs_nn_d192_ist.log 2>&1
)

REM ---- quick test: covariate-shift weights of train feeds (history length x feed length -> test distribution, 15_domain_weights.py)
if exist runs\nn_aux_dw\submission.parquet (echo nn_aux_dw: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_dw --aux-pos 0.3 --seed 1 --istat --dw >> runs_nn_aux_dw.log 2>&1
)

REM ---- flags for the long runs: pick_flags2.py (always --istat; + hf / fcat if they won) + pick_flags3.py (architecture)
set EXTRA2=--istat
for /f "delims=" %%F in ('%PY% pick_flags2.py 2^>^> runs_pick_flags.log') do set EXTRA2=%%F
set ARCH=
for /f "delims=" %%F in ('%PY% pick_flags3.py 2^>^> runs_pick_flags.log') do set ARCH=%%F
echo flags for nn_aux_e8b / nn_aux_e8c: [%EXTRA2% %ARCH%] >> runs_pick_flags.log

REM ---- long run 2: 8 epochs WITHOUT the 32 feature files (OOF score for stack2), EMA, seed 13
if exist runs\nn_aux_e8b\submission.parquet (echo nn_aux_e8b: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8b --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 13 --ema 0.999 --exclude-dir %FEATS%\train %EXTRA2% %ARCH% >> runs_nn_aux_e8b.log 2>&1
)
if exist runs\tr_stack2\submission.parquet (echo stack2 cpu: done) else (
  start "stack2 CPU" /min cmd /c "D:\avitoTech\competition\run_stack2_cpu.bat > D:\avitoTech\competition\run_stack2_cpu_console.log 2>&1"
)

REM ---- long run 3: 8 epochs on all train files, same flags, seed 14
if exist runs\nn_aux_e8c\submission.parquet (echo nn_aux_e8c: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8c --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 14 %EXTRA2% %ARCH% >> runs_nn_aux_e8c.log 2>&1
)

REM ---- long run 4 (no limits on solution size): 12 epochs, same flags, seed 15 — ensemble member + test of epochs > 8
if exist runs\nn_aux_e12\submission.parquet (echo nn_aux_e12: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e12 --aux-pos 0.3 --epochs 12 --eval-every 15000 --seed 15 %EXTRA2% %ARCH% >> runs_nn_aux_e12.log 2>&1
)
echo ALL DONE
