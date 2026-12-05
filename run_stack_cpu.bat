@echo off
REM === CPU part of stacking: NN OOF score -> feature folder -> train-only LightGBM with it. Resumable ===
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F4=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof
if not exist D:\avitoTech\tmp mkdir D:\avitoTech\tmp
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist runs\nn_oof\submission.parquet (echo nn_oof is not ready & exit /b 1)
if exist %FEATS%\nn_oof\test (echo feats nn_oof: already done) else (
  %PY% 08_nnfeat.py --runs runs\nn_oof --feats %FEATS% --out %FEATS%\nn_oof.tmp --with-train > runs_nnfeat_oof.log 2>&1 && move %FEATS%\nn_oof.tmp %FEATS%\nn_oof
)
if exist runs\tr_stack\submission.parquet (echo tr_stack: already done) else (
  %PY% 03_train.py train --feats %F4% --data "%DATA%" --out runs\tr_stack --no-pos --threads 8 > runs_tr_stack.log 2>&1
)
if exist runs\tr_stack_slow\submission.parquet (echo tr_stack_slow: already done) else (
  %PY% 03_train.py train --feats %F4% --data "%DATA%" --out runs\tr_stack_slow --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --early 200 --threads 8 > runs_tr_stack_slow.log 2>&1
)
echo DONE
