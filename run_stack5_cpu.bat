@echo off
REM === Stack v5 (CPU, 11.11): OOF scores of all near members of the ensemble (nn_cv_e16, nn_pair24_e12, nn_pair12_e12,
REM     nn_pair12_s33; all trained WITHOUT the 32 feature files) added to the stack v4 features -> LGB tr_stack5 (no pop_*)
REM     -> blends eq_v6 (5 nets, equal) and eq_v6s (5 nets + stack). Resumable. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F9=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis,%FEATS%\nn_cv_e8,%FEATS%\nn_cv_e12,%FEATS%\nn_cv_e16,%FEATS%\nn_pair24,%FEATS%\nn_pair12,%FEATS%\nn_pair12s33
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500 --ff 0.5
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
call :feat nn_cv_e16 nn_cv_e16
call :feat nn_pair24_e12 nn_pair24
call :feat nn_pair12_e12 nn_pair12
call :feat nn_pair12_s33 nn_pair12s33
if exist runs\tr_stack5\submission.parquet (echo tr_stack5: already done) else (
  %PY% 03_train.py train --feats %F9% --data "%DATA%" --out runs\tr_stack5 --no-pos %STACK_OPTS% --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack5.log 2>&1
)
if exist runs\eq_v6\submission.parquet (echo eq_v6: already done) else (
  %PY% blend_eq.py --runs runs\nn_cv_e12,runs\nn_cv_e16,runs\nn_pair24_e12,runs\nn_pair12_e12,runs\nn_pair12_s33 --data "%DATA%" --out runs\eq_v6 > runs_eq_v6.log 2>&1
)
if exist runs\eq_v6s\submission.parquet (echo eq_v6s: already done) else (
  if exist runs\tr_stack5\submission.parquet %PY% blend_eq.py --runs runs\nn_cv_e12,runs\nn_cv_e16,runs\nn_pair24_e12,runs\nn_pair12_e12,runs\nn_pair12_s33,runs\tr_stack5 --data "%DATA%" --out runs\eq_v6s > runs_eq_v6s.log 2>&1
)
echo DONE
goto :eof

:feat
if exist %FEATS%\%2\test (echo feats %2: already done & goto :eof)
if not exist runs\%1\oof_train (echo %1 has no OOF for the 32 files & goto :eof)
%PY% 08_nnfeat.py --runs runs\%1 --feats %FEATS% --out %FEATS%\%2.tmp --with-train > runs_nnfeat_%2.log 2>&1 && move %FEATS%\%2.tmp %FEATS%\%2
goto :eof
