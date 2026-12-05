@echo off
REM === Stacking on TRAIN (val-stacking failed: 14k feeds = noise; train has 197k feeds with features). Resumable ===
REM 1) nn_oof: NN as nn_aux_e3 (+EMA) but WITHOUT the 32 train files that have boosting features (feats\train)
REM    -> honest out-of-fold NN score for those files (runs\nn_oof\oof_train) + val/test       ~60 min GPU
REM 2) feats\nn_oof\{train,val,test}: NN score aligned to feature rows (08_nnfeat.py --with-train)
REM 3) tr_stack / tr_stack_slow: train-only LightGBM on F3 + NN score (CPU)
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

if exist runs\nn_oof\submission.parquet (echo nn_oof: already done) else (
  %PY% nn_rank.py train --data "%DATA%" --out runs\nn_oof --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 11 --ema 0.999 --exclude-dir %FEATS%\train >> runs_nn_oof.log 2>&1
)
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
