@echo off
REM === Stack v6 (CPU, 14.11): stack v5 features + OOF scores of the six new-config nets (aux 1.0 tau 3: e12s3, e12s4, s36, s37, s38, s39;
REM     all trained WITHOUT the 32 feature files) -> LGB tr_stack6 (no pop_*). Then blends eq6_f32s (eq6_f32 + 2*stack6) and eq_n4s6. Resumable. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F10=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis,%FEATS%\nn_cv_e8,%FEATS%\nn_cv_e12,%FEATS%\nn_cv_e16,%FEATS%\nn_pair24,%FEATS%\nn_pair12,%FEATS%\nn_pair12s33,%FEATS%\nn_e12s3,%FEATS%\nn_e12s4,%FEATS%\nn_s36,%FEATS%\nn_s37,%FEATS%\nn_s38,%FEATS%\nn_s39
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set STACK_OPTS=--lr 0.02 --leaves 31 --min-leaf 500 --ff 0.5
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
call :feat nn_cv_e12s3 nn_e12s3
call :feat nn_cv_e12s4 nn_e12s4
call :feat nn_pair12_s36 nn_s36
call :feat nn_pair12_s37 nn_s37
call :feat nn_pair24_s38 nn_s38
call :feat nn_pair12_s39 nn_s39
if exist runs\tr_stack6\submission.parquet (echo tr_stack6: already done) else (
  %PY% 03_train.py train --feats %F10% --data "%DATA%" --out runs\tr_stack6 --no-pos %STACK_OPTS% --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack6.log 2>&1
)
if exist runs\eq6_f32s\submission.parquet (echo eq6_f32s: already done) else (
  if exist runs\tr_stack6\submission.parquet %PY% blend_eq.py --runs runs\nn_cv_e12s3_f32,runs\nn_cv_e12s3_f32,runs\nn_cv_e12s4_f32,runs\nn_cv_e12s4_f32,runs\nn_pair12_s36_f32,runs\nn_pair12_s37_f32,runs\nn_pair24_s38_f32,runs\nn_pair12_s39_f32,runs\tr_stack6,runs\tr_stack6 --data "%DATA%" --out runs\eq6_f32s > runs_eq6_f32s.log 2>&1
)
echo DONE
goto :eof

:feat
if exist %FEATS%\%2\test (echo feats %2: already done & goto :eof)
if not exist runs\%1\oof_train (echo %1 has no OOF for the 32 files & goto :eof)
%PY% 08_nnfeat.py --runs runs\%1 --feats %FEATS% --out %FEATS%\%2.tmp --with-train > runs_nnfeat_%2.log 2>&1 && move %FEATS%\%2.tmp %FEATS%\%2
goto :eof
