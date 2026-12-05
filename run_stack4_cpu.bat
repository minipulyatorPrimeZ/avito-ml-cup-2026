@echo off
REM === Stack v4 (CPU, 08.11): OOF score of nn_cv_e12 (12 ep, istat+EMA+covis, trained WITHOUT the 32 feature files)
REM     -> feats\nn_cv_e12 -> LGB tr_stack4 on F8 = stack v3 features + nn_cv_e12, feature fraction 0.5 (no pop_*)
REM     -> equal blend nn_cv_e12 + tr_stack4 (eq_v4). Resumable. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F8=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis,%FEATS%\nn_cv_e8,%FEATS%\nn_cv_e12
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500 --ff 0.5
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist runs\nn_cv_e12\submission.parquet (echo nn_cv_e12 is not ready & exit /b 1)
if not exist runs\nn_cv_e12\oof_train (echo nn_cv_e12 has no OOF for the 32 files & exit /b 1)
if exist %FEATS%\nn_cv_e12\test (echo feats nn_cv_e12: already done) else (
  %PY% 08_nnfeat.py --runs runs\nn_cv_e12 --feats %FEATS% --out %FEATS%\nn_cv_e12.tmp --with-train > runs_nnfeat_cv_e12.log 2>&1 && move %FEATS%\nn_cv_e12.tmp %FEATS%\nn_cv_e12
)
if exist runs\tr_stack4\submission.parquet (echo tr_stack4: already done) else (
  %PY% 03_train.py train --feats %F8% --data "%DATA%" --out runs\tr_stack4 --no-pos %STACK_OPTS% --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack4.log 2>&1
)
if exist runs\eq_v4\submission.parquet (echo eq_v4: already done) else (
  if exist runs\tr_stack4\submission.parquet %PY% blend_eq.py --runs runs\nn_cv_e12,runs\tr_stack4 --data "%DATA%" --out runs\eq_v4 > runs_eq_v4.log 2>&1
)
echo DONE
