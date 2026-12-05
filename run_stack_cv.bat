@echo off
REM === Stack v2 + covis (CPU, 08.11): same as tr_stack2 (F5, no pop_*) + feats\covis (16_covis.py: item-item
REM     co-visitation in train histories; train rows - past buckets only, val/test - full train index). ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F6=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b,%FEATS%\covis
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if not exist %FEATS%\covis_nn\DONE (echo covis is not ready & exit /b 1)
if exist runs\tr_stack2_cv\submission.parquet (echo tr_stack2_cv: already done) else (
  %PY% 03_train.py train --feats %F6% --data "%DATA%" --out runs\tr_stack2_cv --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --early 200 --threads 4 --drop "%STACK_DROP%" > runs_tr_stack2_cv.log 2>&1
)
echo DONE
