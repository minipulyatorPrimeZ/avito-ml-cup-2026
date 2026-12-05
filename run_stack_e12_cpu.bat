@echo off
REM === Stack with e12 (CPU, 08.11): OOF score of nn_aux_e12 (12 ep, EMA, trained WITHOUT the 32 feature files)
REM     -> feats\nn_e12 -> LGB tr_stack_e12 on F5 + nn_e12 (no pop_*) -> equal blend e8b + e12 + 2 x stack.
REM     STACK_OPTS: LGB params (tr_stack2 = lr 0.02, 31 leaves, min-leaf 500; change if stack tuning wins). Resumable. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F6=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\nn_e12
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist runs\nn_aux_e12\submission.parquet (echo nn_aux_e12 is not ready & exit /b 1)
if not exist runs\nn_aux_e12\oof_train (echo nn_aux_e12 has no OOF for the 32 files & exit /b 1)
if exist %FEATS%\nn_e12\test (echo feats nn_e12: already done) else (
  %PY% 08_nnfeat.py --runs runs\nn_aux_e12 --feats %FEATS% --out %FEATS%\nn_e12.tmp --with-train > runs_nnfeat_e12.log 2>&1 && move %FEATS%\nn_e12.tmp %FEATS%\nn_e12
)
if exist runs\tr_stack_e12\submission.parquet (echo tr_stack_e12: already done) else (
  %PY% 03_train.py train --feats %F6% --data "%DATA%" --out runs\tr_stack_e12 --no-pos %STACK_OPTS% --early 200 --threads 6 --drop "%STACK_DROP%" > runs_tr_stack_e12.log 2>&1
)
if exist runs\eq_e8b_e12_stack\submission.parquet (echo eq_e8b_e12_stack: already done) else (
  if exist runs\tr_stack_e12\submission.parquet %PY% blend_eq.py --runs runs\nn_aux_e8b,runs\nn_aux_e12,runs\tr_stack_e12,runs\tr_stack_e12 --data "%DATA%" --out runs\eq_e8b_e12_stack > runs_eq_e8b_e12_stack.log 2>&1
)
echo DONE
