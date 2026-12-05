@echo off
REM === Stacking v2 (CPU): OOF score of nn_aux_e8b (8 epochs, trained without the 32 feature files) -> features
REM     -> train-only LightGBM on F3 + nn_oof + nn_e8b scores. Resumable ===
REM     STACK_DROP: features excluded from the LGB (set below after the tr_stack_slow_np test)
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F5=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist runs\nn_aux_e8b\submission.parquet (echo nn_aux_e8b is not ready & exit /b 1)
if exist %FEATS%\nn_e8b\test (echo feats nn_e8b: already done) else (
  %PY% 08_nnfeat.py --runs runs\nn_aux_e8b --feats %FEATS% --out %FEATS%\nn_e8b.tmp --with-train > runs_nnfeat_e8b.log 2>&1 && move %FEATS%\nn_e8b.tmp %FEATS%\nn_e8b
)
if exist runs\tr_stack2\submission.parquet (echo tr_stack2: already done) else (
  %PY% 03_train.py train --feats %F5% --data "%DATA%" --out runs\tr_stack2 --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --early 200 --threads 6 --drop "%STACK_DROP%" > runs_tr_stack2.log 2>&1
)
echo DONE
