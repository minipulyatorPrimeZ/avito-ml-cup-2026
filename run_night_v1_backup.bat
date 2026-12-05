@echo off
REM ======================================================================================================
REM  SINGLE QUEUE. After a power cut just run this file again: finished steps are skipped,
REM  NN training resumes from last.pt (saved every 10 minutes).
REM  GPU (in order): quick tests istat / catf / bias-mlp (~20 min each) -> nn_oof for stacking (~60 min)
REM    -> nn_aux_e8 (8 epochs, ~2.5 h, flags = quick-test winners via pick_flags.py) -> nn_aux_e3_ema -> nn_aux_deep_e3
REM  CPU (parallel, separate minimized windows): run_tr4.bat (LGB with recency weights), run_stack_cpu.bat (after nn_oof)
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

REM ---- stacking: NN without the 32 train files that have boosting features -> OOF score; CPU part in its own window
if exist runs\nn_oof\submission.parquet (echo nn_oof: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_oof --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 11 --ema 0.999 --istat --exclude-dir %FEATS%\train >> runs_nn_oof.log 2>&1
)
if exist runs\tr_stack_slow\submission.parquet (echo stack cpu: done) else (
  start "stack CPU" /min cmd /c "D:\avitoTech\competition\run_stack_cpu.bat > D:\avitoTech\competition\run_stack_cpu_console.log 2>&1"
)

REM ---- long run: 8 epochs with the winning flags
set EXTRA=
for /f "delims=" %%F in ('%PY% pick_flags.py 2^>^> runs_pick_flags.log') do set EXTRA=%%F
echo flags for nn_aux_e8: [%EXTRA%] >> runs_pick_flags.log
if exist runs\nn_aux_e8\submission.parquet (echo nn_aux_e8: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e8 --aux-pos 0.3 --epochs 8 --eval-every 10000 --seed 12 %EXTRA% >> runs_nn_aux_e8.log 2>&1
)

REM ---- the rest
if exist runs\nn_aux_e3_ema\submission.parquet (echo nn_aux_e3_ema: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_e3_ema --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 6 --ema 0.999 >> runs_nn_aux_e3_ema.log 2>&1
)
if exist runs\nn_aux_deep_e3\submission.parquet (echo nn_aux_deep_e3: done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_aux_deep_e3 --aux-pos 0.3 --layers 3 --hist-layers 2 --epochs 3 --eval-every 6000 --seed 10 --ema 0.999 >> runs_nn_aux_deep_e3.log 2>&1
)
echo ALL DONE
