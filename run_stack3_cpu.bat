@echo off
REM === Stack v3 (CPU, 08.11): OOF score of nn_cv_e8 (8 ep, istat+EMA+covis, trained WITHOUT the 32 feature files)
REM     -> feats\nn_cv_e8 -> LGB tr_stack3cv on F7 = tr_stack2 features + covis + nn_cv_e8 (no pop_*)
REM     -> equal blend e8b + e8c + nn_cv_e8 + 2 x stack (eq_v3). Resumable. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F7=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis,%FEATS%\nn_cv_e8
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist runs\nn_cv_e8\submission.parquet (echo nn_cv_e8 is not ready & exit /b 1)
if not exist runs\nn_cv_e8\oof_train (echo nn_cv_e8 has no OOF for the 32 files & exit /b 1)
if exist %FEATS%\nn_cv_e8\test (echo feats nn_cv_e8: already done) else (
  %PY% 08_nnfeat.py --runs runs\nn_cv_e8 --feats %FEATS% --out %FEATS%\nn_cv_e8.tmp --with-train > runs_nnfeat_cv_e8.log 2>&1 && move %FEATS%\nn_cv_e8.tmp %FEATS%\nn_cv_e8
)
if exist runs\tr_stack3cv\submission.parquet (echo tr_stack3cv: already done) else (
  %PY% 03_train.py train --feats %F7% --data "%DATA%" --out runs\tr_stack3cv --no-pos %STACK_OPTS% --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack3cv.log 2>&1
)
if exist runs\eq_v3\submission.parquet (echo eq_v3: already done) else (
  if exist runs\tr_stack3cv\submission.parquet %PY% blend_eq.py --runs runs\nn_aux_e8b,runs\nn_aux_e8c,runs\nn_cv_e8,runs\tr_stack3cv,runs\tr_stack3cv --data "%DATA%" --out runs\eq_v3 > runs_eq_v3.log 2>&1
)
echo DONE
