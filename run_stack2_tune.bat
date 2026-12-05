@echo off
REM === Stack v2 tuning (CPU, 08.11): same data as tr_stack2 (F5 = feats, extra1, distill, nn_oof, nn_e8b; no pop_*).
REM     tr_stack2 = lr 0.02, 31 leaves, min-leaf 500, ff 0.8 -> val 0.38358. Variants: ff 0.5 (strong NN score dominates,
REM     force other features), 63 leaves / min-leaf 300. Resumable: finished variants are skipped. ===
chcp 65001 > nul
cd /d D:\avitoTech\competition
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set PY=python3.10
set DATA=D:\avitoTech\competition\competition
set FEATS=D:\avitoTech\feats
set F5=%FEATS%,%FEATS%\extra1,%FEATS%\distill,%FEATS%\nn_oof,%FEATS%\nn_e8b
set STACK_DROP=pop_hist,pop_cand,pop_cand_rk
set TEMP=D:\avitoTech\tmp
set TMP=D:\avitoTech\tmp
if exist runs\tr_stack2_ff5\submission.parquet (echo tr_stack2_ff5: already done) else (
  %PY% 03_train.py train --feats %F5% --data "%DATA%" --out runs\tr_stack2_ff5 --no-pos --lr 0.02 --leaves 31 --min-leaf 500 --early 200 --threads 6 --ff 0.5 --drop "%STACK_DROP%" > runs_tr_stack2_ff5.log 2>&1
)
if exist runs\tr_stack2_l63\submission.parquet (echo tr_stack2_l63: already done) else (
  %PY% 03_train.py train --feats %F5% --data "%DATA%" --out runs\tr_stack2_l63 --no-pos --lr 0.02 --leaves 63 --min-leaf 300 --early 200 --threads 6 --drop "%STACK_DROP%" > runs_tr_stack2_l63.log 2>&1
)
echo DONE
